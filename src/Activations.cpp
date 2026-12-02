#include "Activations.h"
#include <cmath>
#include <cmath>

namespace activations {

double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double sigmoidDerivative(double x) {
    const double s = sigmoid(x);
    return s * (1.0 - s);
}

double relu(double x) {
    return x > 0.0 ? x : 0.0;
}

double reluDerivative(double x) {
    return x > 0.0 ? 1.0 : 0.0;
}

Matrix softmax(const Matrix& scores) {
    // Subtracting the largest score first keeps exp() from overflowing.
    // It doesn't change the answer, because softmax only cares about differences.
    const std::size_t best = scores.argmax();
    const double maxScore = scores(best / scores.cols(), best % scores.cols());
    Matrix shifted = scores.apply([maxScore](double v) { return std::exp(v - maxScore); });
    return shifted * (1.0 / shifted.sum());
}

Matrix derivative(Activation kind, const Matrix& z) {
    switch (kind) {
        case Activation::Sigmoid: return z.apply(sigmoidDerivative);
        case Activation::ReLU:    return z.apply(reluDerivative);
        case Activation::Softmax:
            throw std::logic_error("Softmax derivative is handled together with the loss");
    }
    return z;  // unreachable
}

Matrix apply(Activation kind, const Matrix& z) {
    switch (kind) {
        case Activation::Sigmoid: return z.apply(sigmoid);
        case Activation::ReLU:    return z.apply(relu);
        case Activation::Softmax: return softmax(z);
    }
    return z;  // unreachable, keeps the compiler happy
}

}  // namespace activations