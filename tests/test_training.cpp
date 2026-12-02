#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "Activations.h"
#include "Loss.h"
#include "Network.h"
#include "Trainer.h"

// ---------- Loss ----------

TEST(LossTest, OneHot) {
    Matrix t = loss::oneHot(3);
    EXPECT_EQ(t.rows(), 10u);
    EXPECT_DOUBLE_EQ(t.sum(), 1.0);
    EXPECT_DOUBLE_EQ(t(3, 0), 1.0);
    EXPECT_THROW(loss::oneHot(10), std::invalid_argument);
}

TEST(LossTest, CrossEntropyIsSmallWhenConfidentAndRight) {
    Matrix p = {{0.01}, {0.99}};
    EXPECT_NEAR(loss::crossEntropy(p, 1), -std::log(0.99), 1e-9);   // about 0.01
    EXPECT_NEAR(loss::crossEntropy(p, 0), -std::log(0.01), 1e-9);   // about 4.6
    EXPECT_LT(loss::crossEntropy(p, 1), loss::crossEntropy(p, 0));
}

TEST(LossTest, CrossEntropyNeverInfinite) {
    Matrix p = {{0.0}, {1.0}};
    EXPECT_TRUE(std::isfinite(loss::crossEntropy(p, 0)));
}

// ---------- Activation slopes ----------

TEST(DerivativeTest, ReLUAndSigmoid) {
    Matrix z = {{-2.0}, {0.0}, {3.0}};
    EXPECT_EQ(activations::derivative(Activation::ReLU, z), (Matrix{{0.0}, {0.0}, {1.0}}));
    EXPECT_DOUBLE_EQ(activations::derivative(Activation::Sigmoid, z)(1, 0), 0.25);
    EXPECT_THROW(activations::derivative(Activation::Softmax, z), std::logic_error);
}

// ---------- Gradient check: the most important test ----------
//
// Backprop computes every weight's gradient with calculus.
// Here we ALSO estimate it the slow, simple way:
//   nudge one weight up a tiny bit, nudge it down, and see how the loss changes.
// If the two answers match, backprop is correct.

namespace {

double lossFor(Network& net, const Matrix& x, int label) {
    return loss::crossEntropy(net.forward(x), label);
}

void checkGradients(Activation hidden) {
    Network net({4, 5, 3}, 11, hidden);
    const Matrix x = {{0.2}, {-0.4}, {0.7}, {0.1}};
    const int label = 2;

    net.zeroGradients();
    Matrix out = net.forward(x);
    net.backward(out, label);

    const double h = 1e-5;
    for (std::size_t L = 0; L < net.layers().size(); ++L) {
        Layer& layer = net.layers()[L];
        const Matrix analyticW = layer.gradWeights();
        const Matrix analyticB = layer.gradBiases();

        for (std::size_t r = 0; r < layer.outputSize(); ++r) {
            // ---- each weight in this row ----
            for (std::size_t c = 0; c < layer.inputSize(); ++c) {
                Matrix w = layer.weights();
                const double original = w(r, c);
                w(r, c) = original + h; layer.setWeights(w);
                const double up = lossFor(net, x, label);
                w(r, c) = original - h; layer.setWeights(w);
                const double down = lossFor(net, x, label);
                w(r, c) = original;     layer.setWeights(w);

                const double numeric = (up - down) / (2.0 * h);
                EXPECT_NEAR(analyticW(r, c), numeric, 1e-6)
                    << "weight (" << r << "," << c << ") in layer " << L;
            }
            // ---- this row's bias ----
            Matrix b = layer.biases();
            const double original = b(r, 0);
            b(r, 0) = original + h; layer.setBiases(b);
            const double up = lossFor(net, x, label);
            b(r, 0) = original - h; layer.setBiases(b);
            const double down = lossFor(net, x, label);
            b(r, 0) = original;     layer.setBiases(b);

            EXPECT_NEAR(analyticB(r, 0), (up - down) / (2.0 * h), 1e-6)
                << "bias " << r << " in layer " << L;
        }
    }
}

}  // namespace

TEST(GradientCheck, SigmoidHiddenLayer) { checkGradients(Activation::Sigmoid); }
TEST(GradientCheck, ReLUHiddenLayer) { checkGradients(Activation::ReLU); }

// ---------- Gradient descent ----------

TEST(GradientDescent, OneStepLowersTheLoss) {
    Network net({4, 6, 3}, 3);
    const Matrix x = {{0.5}, {0.1}, {-0.3}, {0.8}};
    const int label = 0;

    const double before = lossFor(net, x, label);
    net.zeroGradients();
    net.backward(net.forward(x), label);
    net.applyGradients(0.1, 1);
    const double after = lossFor(net, x, label);

    EXPECT_LT(after, before);   // one step downhill = a smaller mistake
}

TEST(GradientDescent, ZeroGradientsClearsTotals) {
    Network net({2, 2}, 1);
    net.backward(net.forward(Matrix{{1.0}, {0.5}}), 1);
    net.zeroGradients();
    EXPECT_EQ(net.layers()[0].gradWeights(), Matrix::zeros(2, 2));
    EXPECT_EQ(net.layers()[0].gradBiases(), Matrix::zeros(2, 1));
}

// ---------- Trainer ----------

TEST(TrainerTest, LearnsASimplePattern) {
    // Tiny made-up task: the label is the position of the biggest input.
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::vector<Sample> data;
    for (int i = 0; i < 300; ++i) {
        Matrix x(3, 1);
        for (std::size_t j = 0; j < 3; ++j) x(j, 0) = dist(rng);
        data.push_back({x, static_cast<int>(x.argmax())});
    }

    Network net({3, 16, 3}, 9);
    const double before = net.accuracy(data);

    TrainingConfig config;
    config.epochs = 30;
    config.batchSize = 10;
    config.learningRate = 0.5;
    Trainer trainer(net, config);
    auto history = trainer.train(data, data);

    ASSERT_EQ(history.size(), 30u);
    EXPECT_LT(history.back().averageLoss, history.front().averageLoss);
    EXPECT_GT(history.back().testAccuracy, 0.9);
    EXPECT_GT(history.back().testAccuracy, before);
}

TEST(TrainerTest, RejectsBadSettings) {
    Network net({2, 2});
    TrainingConfig config;
    config.batchSize = 0;
    EXPECT_THROW(Trainer(net, config), std::invalid_argument);
}