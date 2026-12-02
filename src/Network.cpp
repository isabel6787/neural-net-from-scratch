#include "Network.h"

#include <stdexcept>
#include "Loss.h"

Network::Network(const std::vector<std::size_t>& layerSizes, unsigned seed,
                 Activation hiddenActivation)
    : rng_(seed) {
    if (layerSizes.size() < 2) {
        throw std::invalid_argument("Network: need at least an input and an output size");
    }
    for (std::size_t i = 0; i + 1 < layerSizes.size(); ++i) {
        const bool isLast = (i + 2 == layerSizes.size());
        layers_.emplace_back(layerSizes[i], layerSizes[i + 1],
                             isLast ? Activation::Softmax : hiddenActivation, rng_);
    }
}

Matrix Network::forward(const Matrix& input) {
    Matrix signal = input;
    for (Layer& layer : layers_) {
        signal = layer.forward(signal);   // each layer's output is the next one's input
    }
    return signal;
}

int Network::predict(const Matrix& input) {
    return static_cast<int>(forward(input).argmax());
}

double Network::accuracy(const std::vector<Sample>& samples) {
    if (samples.empty()) return 0.0;
    std::size_t correct = 0;
    for (const Sample& s : samples) {
        if (predict(s.image) == s.label) ++correct;
    }
    return static_cast<double>(correct) / static_cast<double>(samples.size());
}

void Network::backward(const Matrix& output, int label) {
    // Step 1: the mistake at the output.
    // With softmax + cross-entropy, the math simplifies to (what we said - what was right).
    Matrix delta = output - loss::oneHot(label, output.rows());

    // Step 2: walk backward through the layers, last to first.
    for (std::size_t i = layers_.size(); i-- > 0;) {
        Matrix blameForInput = layers_[i].backward(delta);
        if (i > 0) {
            // Turn "blame for the previous layer's output" into "blame for its z"
            // by multiplying by the slope of its activation.
            const Layer& previous = layers_[i - 1];
            delta = blameForInput.hadamard(
                activations::derivative(previous.activation(), previous.lastZ()));
        }
    }
}

void Network::zeroGradients() {
    for (Layer& layer : layers_) layer.zeroGradients();
}

void Network::applyGradients(double learningRate, std::size_t batchSize) {
    for (Layer& layer : layers_) layer.applyGradients(learningRate, batchSize);
}