#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>

#include "Activations.h"
#include "Layer.h"
#include "Network.h"

// Activations 

TEST(Activations, Sigmoid) {
    EXPECT_DOUBLE_EQ(activations::sigmoid(0.0), 0.5);
    EXPECT_NEAR(activations::sigmoid(10.0), 1.0, 1e-4);
    EXPECT_NEAR(activations::sigmoid(-10.0), 0.0, 1e-4);
    EXPECT_DOUBLE_EQ(activations::sigmoidDerivative(0.0), 0.25);
}

TEST(Activations, ReLU) {
    EXPECT_DOUBLE_EQ(activations::relu(3.5), 3.5);
    EXPECT_DOUBLE_EQ(activations::relu(-2.0), 0.0);
    EXPECT_DOUBLE_EQ(activations::reluDerivative(3.5), 1.0);
    EXPECT_DOUBLE_EQ(activations::reluDerivative(-2.0), 0.0);
}

TEST(Activations, SoftmaxSumsToOne) {
    Matrix scores = {{1.0}, {2.0}, {3.0}};
    Matrix p = activations::softmax(scores);
    EXPECT_NEAR(p.sum(), 1.0, 1e-12);
    EXPECT_EQ(p.argmax(), 2u);   // biggest score -> biggest probability
    // Known values: e^1, e^2, e^3 divided by their sum
    EXPECT_NEAR(p(0, 0), 0.09003057, 1e-7);
    EXPECT_NEAR(p(2, 0), 0.66524096, 1e-7);
}

TEST(Activations, SoftmaxHandlesHugeScores) {
    // Without the "subtract the max" trick, exp(1000) would overflow to infinity.
    Matrix scores = {{1000.0}, {1001.0}};
    Matrix p = activations::softmax(scores);
    EXPECT_FALSE(std::isnan(p(0, 0)));
    EXPECT_NEAR(p.sum(), 1.0, 1e-12);
}

//Layer 

TEST(LayerTest, ForwardWithKnownWeights) {
    std::mt19937 rng(1);
    Layer layer(3, 2, Activation::ReLU, rng);
    layer.setWeights(Matrix{{1, 2, 3}, {-1, -1, -1}});
    layer.setBiases(Matrix{{0.5}, {0.0}});

    Matrix out = layer.forward(Matrix{{1}, {0}, {2}});
    // z = [1+0+6+0.5, -1-0-2+0] = [7.5, -3]; ReLU -> [7.5, 0]
    EXPECT_EQ(out, (Matrix{{7.5}, {0.0}}));
    EXPECT_EQ(layer.lastZ(), (Matrix{{7.5}, {-3.0}}));   // saved for backprop
}

TEST(LayerTest, RejectsWrongInputSize) {
    std::mt19937 rng(1);
    Layer layer(3, 2, Activation::Sigmoid, rng);
    EXPECT_THROW(layer.forward(Matrix(4, 1)), std::invalid_argument);
}

TEST(LayerTest, BiasesStartAtZero) {
    std::mt19937 rng(1);
    Layer layer(784, 128, Activation::ReLU, rng);
    EXPECT_EQ(layer.biases(), Matrix::zeros(128, 1));
    EXPECT_EQ(layer.weights().rows(), 128u);
    EXPECT_EQ(layer.weights().cols(), 784u);
}

// Network 

TEST(NetworkTest, BuildsLayersWithRightShapes) {
    Network net({784, 128, 10});
    ASSERT_EQ(net.layers().size(), 2u);
    EXPECT_EQ(net.layers()[0].inputSize(), 784u);
    EXPECT_EQ(net.layers()[0].outputSize(), 128u);
    EXPECT_EQ(net.layers()[1].outputSize(), 10u);
    EXPECT_EQ(net.layers()[1].activation(), Activation::Softmax);
}

TEST(NetworkTest, OutputIsTenProbabilities) {
    Network net({784, 128, 10});
    Matrix out = net.forward(Matrix(784, 1, 0.5));
    EXPECT_EQ(out.rows(), 10u);
    EXPECT_NEAR(out.sum(), 1.0, 1e-9);
    for (std::size_t i = 0; i < 10; ++i) {
        EXPECT_GE(out(i, 0), 0.0);
        EXPECT_LE(out(i, 0), 1.0);
    }
}

TEST(NetworkTest, PredictIsBetweenZeroAndNine) {
    Network net({784, 32, 10});
    int guess = net.predict(Matrix(784, 1, 0.1));
    EXPECT_GE(guess, 0);
    EXPECT_LE(guess, 9);
}

TEST(NetworkTest, SameSeedSameNetwork) {
    Network a({784, 16, 10}, 7), b({784, 16, 10}, 7);
    Matrix x(784, 1, 0.3);
    EXPECT_EQ(a.forward(x), b.forward(x));
}

TEST(NetworkTest, AccuracyCountsCorrectGuesses) {
    // A tiny 2 -> 2 network with hand-picked weights so we know the answers.
    Network net({2, 2});
    net.layers()[0].setWeights(Matrix{{1, 0}, {0, 1}});   // guess = whichever input is bigger
    std::vector<Sample> samples = {
        {Matrix{{0.9}, {0.1}}, 0},   // right
        {Matrix{{0.2}, {0.8}}, 1},   // right
        {Matrix{{0.7}, {0.3}}, 1},   // wrong
        {Matrix{{0.1}, {0.6}}, 1},   // right
    };
    EXPECT_DOUBLE_EQ(net.accuracy(samples), 0.75);
}

TEST(NetworkTest, NeedsAtLeastTwoSizes) {
    EXPECT_THROW(Network({784}), std::invalid_argument);
}