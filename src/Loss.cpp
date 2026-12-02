#include "Loss.h"

#include <cmath>
#include <stdexcept>

namespace loss {

Matrix oneHot(int label, std::size_t classes) {
    if (label < 0 || static_cast<std::size_t>(label) >= classes) {
        throw std::invalid_argument("oneHot: label out of range");
    }
    Matrix target(classes, 1, 0.0);
    target(static_cast<std::size_t>(label), 0) = 1.0;
    return target;
}

double crossEntropy(const Matrix& probabilities, int label) {
    // A tiny epsilon stops log(0) = -infinity if the network is 100% wrong.
    const double epsilon = 1e-12;
    const double p = probabilities(static_cast<std::size_t>(label), 0);
    return -std::log(p + epsilon);
}

}  