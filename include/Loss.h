#pragma once

#include <cstddef>

#include "Matrix.h"

// The loss is the network's "mistake score" for one picture: 0 = perfect, bigger = worse.
namespace loss {

// A column of zeros with a single 1 at the correct digit.
// oneHot(3) = [0 0 0 1 0 0 0 0 0 0] (as a 10 x 1 column)
Matrix oneHot(int label, std::size_t classes = 10);

// Cross-entropy: -log(probability the network gave to the correct digit).
//   99% sure of the right answer -> loss 0.01 (small)
//   1% sure of the right answer  -> loss 4.6  (big)
double crossEntropy(const Matrix& probabilities, int label);

}  