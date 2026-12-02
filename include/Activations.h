#pragma once

#include "Matrix.h"

// Activation functions decide how strongly each neuron "fires".
// Without them, stacking layers would only ever learn straight-line patterns.
enum class Activation {
    Sigmoid,   // squashes any number into (0, 1)
    ReLU,      // keeps positives, turns negatives into 0
    Softmax    // turns a column of scores into probabilities that sum to 1
};

namespace activations {

double sigmoid(double x);
double sigmoidDerivative(double x);   // derivative at x, needed for backprop (Milestone 3)
double relu(double x);
double reluDerivative(double x);

// Softmax works on a whole column (one score per digit), not one number at a time.
Matrix softmax(const Matrix& scores);

// Apply the chosen activation to a column of values.
Matrix apply(Activation kind, const Matrix& z);

// The slope of the activation at every value of z (Sigmoid and ReLU only).
// Softmax is skipped: with cross-entropy loss its slope simplifies to (output - target).
Matrix derivative(Activation kind, const Matrix& z);
}  