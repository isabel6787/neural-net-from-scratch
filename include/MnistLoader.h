#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "Matrix.h"

// One handwritten digit: its pixels and the correct answer.
struct Sample {
    Matrix image;   // 784 x 1 column, each pixel scaled to 0.0 (white) .. 1.0 (black)
    int label = 0;  // the real digit, 0-9
};

// Reads the MNIST files (IDX format) into a list of samples.
//   imagesPath: e.g. "data/train-images-idx3-ubyte"
//   labelsPath: e.g. "data/train-labels-idx1-ubyte"
//   limit:      read at most this many samples (0 = all of them)
// Throws std::runtime_error if a file is missing or not in MNIST format.
std::vector<Sample> loadMnist(const std::string& imagesPath,
                              const std::string& labelsPath,
                              std::size_t limit = 0);

// Draws a 28 x 28 image as text, handy for checking the loader by eye.
std::string asciiArt(const Matrix& image, std::size_t width = 28);