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
// It remembers its last input and z, because backpropagation needs them.
class Layer {
public:
    Layer(std::size_t inputSize, std::size_t outputSize,
          Activation activation, std::mt19937& rng);

    // ----- Forward: input -> output -----
    Matrix forward(const Matrix& input);

    // ----- Backward: learning from a mistake -----                       // NEW
    // delta = how much the loss changes when each neuron's z changes (outputSize x 1).
    // Adds this sample's weight and bias gradients to the running totals,
    // and returns how much the loss changes with each INPUT (inputSize x 1),
    // so the layer before this one can keep going backward.
    Matrix backward(const Matrix& delta);                                  // NEW

    // Forget the running gradient totals (call before each mini-batch).
    void zeroGradients();                                                  // NEW

    // Take one step downhill: weights -= learningRate * (average gradient).
    void applyGradients(double learningRate, std::size_t batchSize);       // NEW

    // ----- Getters and setters -----
    std::size_t inputSize() const { return weights_.cols(); }
    std::size_t outputSize() const { return weights_.rows(); }
    Activation activation() const { return activation_; }

    const Matrix& weights() const { return weights_; }
    const Matrix& biases() const { return biases_; }
    void setWeights(const Matrix& w);   // used by tests, and by ModelIO later
    void setBiases(const Matrix& b);

    const Matrix& gradWeights() const { return gradWeights_; }             // NEW
    const Matrix& gradBiases() const { return gradBiases_; }               // NEW

    const Matrix& lastInput() const { return lastInput_; }
    const Matrix& lastZ() const { return lastZ_; }

private:
    Matrix weights_;       // outputSize x inputSize
    Matrix biases_;        // outputSize x 1
    Activation activation_;

    Matrix gradWeights_;   // NEW: running total of weight gradients in this mini-batch
    Matrix gradBiases_;    // NEW: running total of bias gradients in this mini-batch

    Matrix lastInput_;     // saved during forward, used by backward
    Matrix lastZ_;         // saved during forward, used by backward
};