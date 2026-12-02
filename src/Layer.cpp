#include "Layer.h"
#include <stdexcept>
#include <string>

Layer::Layer(std::size_t inputSize, std::size_t outputSize,
             Activation activation, std::mt19937& rng)
    : weights_(Matrix::randomXavier(outputSize, inputSize, rng)),
      biases_(Matrix::zeros(outputSize, 1)),
      activation_(activation),
      gradWeights_(Matrix::zeros(outputSize, inputSize)),
      gradBiases_(Matrix::zeros(outputSize, 1)) {}

Matrix Layer::forward(const Matrix& input) {
    if (input.rows() != inputSize() || input.cols() != 1) {
        throw std::invalid_argument("Layer: expected a column of " +
                                    std::to_string(inputSize()) + " inputs");
    }
    lastInput_ = input;
    lastZ_ = weights_ * input + biases_;
    return activations::apply(activation_, lastZ_);
}

Matrix Layer::backward(const Matrix& delta) {
    if (delta.rows() != outputSize() || delta.cols() != 1) {
        throw std::invalid_argument("Layer::backward: delta has the wrong shape");
    }
    // How much each weight caused the mistake:
    //   (outputSize x 1) * (1 x inputSize) = outputSize x inputSize, same shape as weights.
    gradWeights_ += delta * lastInput_.transpose();
    // Each bias adds straight into z, so its gradient is just delta.
    gradBiases_ += delta;
    // Send the blame back to the inputs:
    //   (inputSize x outputSize) * (outputSize x 1) = inputSize x 1.
    return weights_.transpose() * delta;
}

void Layer::zeroGradients() {
    gradWeights_ = Matrix::zeros(outputSize(), inputSize());
    gradBiases_ = Matrix::zeros(outputSize(), 1);
}

void Layer::applyGradients(double learningRate, std::size_t batchSize) {
    if (batchSize == 0) return;
    const double step = learningRate / static_cast<double>(batchSize);
    weights_ -= gradWeights_ * step;
    biases_ -= gradBiases_ * step;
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