#include "Layer.h"

#include <stdexcept>
#include <string>

Layer::Layer(std::size_t inputSize, std::size_t outputSize,
             Activation activation, std::mt19937& rng)
    : weights_(Matrix::randomXavier(outputSize, inputSize, rng)),
      biases_(Matrix::zeros(outputSize, 1)),
      activation_(activation) {}

Matrix Layer::forward(const Matrix& input) {
    if (input.rows() != inputSize() || input.cols() != 1) {
        throw std::invalid_argument("Layer: expected a column of " +
                                    std::to_string(inputSize()) + " inputs");
    }
    lastInput_ = input;
    lastZ_ = weights_ * input + biases_;
    return activations::apply(activation_, lastZ_);
}

void Layer::setWeights(const Matrix& w) {
    if (w.rows() != weights_.rows() || w.cols() != weights_.cols())
        throw std::invalid_argument("Layer: new weights have the wrong shape");
    weights_ = w;
}

void Layer::setBiases(const Matrix& b) {
    if (b.rows() != biases_.rows() || b.cols() != 1)
        throw std::invalid_argument("Layer: new biases have the wrong shape");
    biases_ = b;
}