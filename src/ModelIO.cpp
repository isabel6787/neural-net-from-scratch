#include "ModelIO.h"

#include <cstddef>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

const std::string kMagic = "NEURALNET";
constexpr int kVersion = 1;

std::string activationName(Activation a) {
    switch (a) {
        case Activation::Sigmoid: return "sigmoid";
        case Activation::ReLU:    return "relu";
        case Activation::Softmax: return "softmax";
    }
    return "unknown";
}

Activation activationFromName(const std::string& name) {
    if (name == "sigmoid") return Activation::Sigmoid;
    if (name == "relu") return Activation::ReLU;
    throw std::runtime_error("ModelIO: unknown hidden activation '" + name + "'");
}

// Reads one word and checks it is exactly what we expect.
void expectWord(std::ifstream& in, const std::string& expected, const std::string& path) {
    std::string word;
    if (!(in >> word) || word != expected) {
        throw std::runtime_error("ModelIO: " + path + " is not a saved model (expected '" +
                                 expected + "')");
    }
}

// Reads rows x cols numbers into a new matrix.
Matrix readMatrix(std::ifstream& in, std::size_t rows, std::size_t cols,
                  const std::string& path) {
    Matrix m(rows, cols);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            if (!(in >> m(r, c))) {
                throw std::runtime_error("ModelIO: " + path + " ended early or has a bad number");
            }
        }
    }
    return m;
}

void writeMatrix(std::ofstream& out, const Matrix& m) {
    for (std::size_t r = 0; r < m.rows(); ++r) {
        for (std::size_t c = 0; c < m.cols(); ++c) {
            if (c > 0) out << ' ';
            out << m(r, c);
        }
        out << '\n';
    }
}

}  

namespace modelio {

void save(const Network& network, const std::string& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("ModelIO: could not write " + path);

    // Enough digits that every number reads back EXACTLY the same.
    out.precision(std::numeric_limits<double>::max_digits10);

    const auto& layers = network.layers();

    // Header
    out << kMagic << ' ' << kVersion << '\n';
    out << "sizes " << layers.size() + 1 << ' ' << layers.front().inputSize();
    for (const Layer& layer : layers) out << ' ' << layer.outputSize();
    out << '\n';
    // Every hidden layer shares one activation; a 1-layer network has none, so say relu.
    const Activation hidden = layers.size() > 1 ? layers.front().activation() : Activation::ReLU;
    out << "hidden " << activationName(hidden) << '\n';

    // Weights and biases, layer by layer 
    for (const Layer& layer : layers) {
        writeMatrix(out, layer.weights());
        writeMatrix(out, layer.biases().transpose());   // biases on one line
    }

    if (!out) throw std::runtime_error("ModelIO: error while writing " + path);
}

Network load(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("ModelIO: could not open " + path);

    // Header 
    expectWord(in, kMagic, path);
    int version = 0;
    if (!(in >> version) || version != kVersion) {
        throw std::runtime_error("ModelIO: " + path + " has an unsupported version");
    }

    expectWord(in, "sizes", path);
    std::size_t count = 0;
    if (!(in >> count) || count < 2) {
        throw std::runtime_error("ModelIO: " + path + " has a bad layer count");
    }
    std::vector<std::size_t> sizes(count);
    for (std::size_t& s : sizes) {
        if (!(in >> s) || s == 0) {
            throw std::runtime_error("ModelIO: " + path + " has a bad layer size");
        }
    }

    expectWord(in, "hidden", path);
    std::string hiddenName;
    in >> hiddenName;

    // Build a network of the right shape, then fill in the saved numbers
    Network network(sizes, 0, activationFromName(hiddenName));
    for (Layer& layer : network.layers()) {
        layer.setWeights(readMatrix(in, layer.outputSize(), layer.inputSize(), path));
        layer.setBiases(readMatrix(in, 1, layer.outputSize(), path).transpose());
    }
    return network;
}

} 