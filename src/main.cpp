#include <iostream>

#include "Matrix.h"

// Milestone 1 demo: shows the Matrix class working.

int main() {
    Matrix weights = {{1, 2, 3},
                      {4, 5, 6}};   // 2 x 3
    Matrix input = {{1},
                    {0},
                    {2}};           // 3 x 1
    Matrix bias = {{0.5},
                   {-1}};           // 2 x 1

    // This is exactly what one network layer does: output = W * x + b
    Matrix output = weights * input + bias;

    std::cout << "weights:\n" << weights
              << "\ninput:\n" << input
              << "\nbias:\n" << bias
              << "\noutput = weights * input + bias:\n" << output
              << "\nweights transposed:\n" << weights.transpose();
    return 0;
}