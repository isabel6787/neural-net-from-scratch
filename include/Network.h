#pragma once

#include <cstddef>
#include <random>
#include <vector>

#include "Layer.h"
#include "Matrix.h"
#include "MnistLoader.h"

// The whole network: a list of layers that pass their outputs along, one to the next.
//
// Example: Network net({784, 128, 10});
//   784 inputs (one per pixel) -> 128 hidden neurons (ReLU) -> 10 outputs (softmax)
class Network {
public:
    // layerSizes: number of neurons in each layer, from input to output.
    // Hidden layers use `hiddenActivation`; the last layer always uses softmax.
    explicit Network(const std::vector<std::size_t>& layerSizes,
                     unsigned seed = 42,
                     Activation hiddenActivation = Activation::ReLU);

    // Runs one image through every layer and returns 10 probabilities (one per digit).
    Matrix forward(const Matrix& input);

    // The network's guess: the digit with the highest probability.
    int predict(const Matrix& input);

    // Fraction of samples the network gets right, from 0.0 to 1.0.
    double accuracy(const std::vector<Sample>& samples);


    // Backpropagation for ONE sample. Call forward(image) first, then
    // backward(output, label). Adds this sample's gradients to every layer's totals.
    void backward(const Matrix& output, int label);

    void zeroGradients();                                             // before each mini-batch
    void applyGradients(double learningRate, std::size_t batchSize);  // after each mini-batch

    std::vector<Layer>& layers() { return layers_; }
    const std::vector<Layer>& layers() const { return layers_; }

private:
    std::mt19937 rng_;
    std::vector<Layer> layers_;
};