#pragma once

#include <string>

#include "Network.h"

// Saving and loading a trained network, so you only have to train once.
//
// The file is plain text, so you can open it and look inside:
//
//     NEURALNET 1            <- a "secret code" and version, like MNIST's magic numbers
//     sizes 3 784 128 10     <- how many sizes, then each one
//     hidden relu            <- the hidden layers' activation
//     <weights of layer 1, one row per line>
//     <biases of layer 1, on one line>
//     <weights of layer 2, ...>
//     ...
namespace modelio {

// Writes every layer's weights and biases to a file.
// Throws std::runtime_error if the file can't be written.
void save(const Network& network, const std::string& path);

// Builds a network from a saved file, with exactly the saved weights.
// Throws std::runtime_error if the file is missing or not a saved model.
Network load(const std::string& path);

}  