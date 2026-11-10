#pragma once

#include <cstddef>
#include <random>

#include "Activations.h"
#include "Matrix.h"

// One layer of neurons. It takes a column of inputs and produces a column of outputs:
//
//     z      = weights * input + biases     (each neuron adds up its weighted inputs)
//     output = activation(z)                (each neuron decides how strongly to fire)
//
// It remembers its last input and z, because backpropagation (Milestone 3) needs them.
class Layer {
public:
    Layer(std::size_t inputSize, std::size_t outputSize,
          Activation activation, std::mt19937& rng);

    Matrix forward(const Matrix& input);

    std::size_t inputSize() const { return weights_.cols(); }
    std::size_t outputSize() const { return weights_.rows(); }
    Activation activation() const { return activation_; }

    const Matrix& weights() const { return weights_; }
    const Matrix& biases() const { return biases_; }
    void setWeights(const Matrix& w);   // used by tests now, and by ModelIO later
    void setBiases(const Matrix& b);

    const Matrix& lastInput() const { return lastInput_; }
    const Matrix& lastZ() const { return lastZ_; }

private:
    Matrix weights_;     // outputSize x inputSize
    Matrix biases_;      // outputSize x 1
    Activation activation_;

    Matrix lastInput_;   // saved for backprop
    Matrix lastZ_;       // saved for backprop
};