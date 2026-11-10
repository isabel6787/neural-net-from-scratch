#include "Network.h"

#include <stdexcept>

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