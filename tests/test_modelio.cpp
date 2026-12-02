#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

#include "ModelIO.h"
#include "Network.h"

namespace {

// Deletes the test file when the test ends, even if the test fails.
struct TempFile {
    std::string path;
    explicit TempFile(std::string p) : path(std::move(p)) {}
    ~TempFile() { std::remove(path.c_str()); }
};

}  // namespace

TEST(ModelIOTest, SaveThenLoadGivesTheSameNetwork) {
    TempFile file("test_roundtrip.model");
    Network original({784, 32, 10}, 5);
    modelio::save(original, file.path);

    Network loaded = modelio::load(file.path);

    ASSERT_EQ(loaded.layers().size(), original.layers().size());
    for (std::size_t i = 0; i < original.layers().size(); ++i) {
        // Exactly equal, not just close: no precision is lost.
        EXPECT_EQ(loaded.layers()[i].weights(), original.layers()[i].weights());
        EXPECT_EQ(loaded.layers()[i].biases(), original.layers()[i].biases());
        EXPECT_EQ(loaded.layers()[i].activation(), original.layers()[i].activation());
    }

    Matrix x(784, 1, 0.25);
    EXPECT_EQ(loaded.forward(x), original.forward(x));
}

TEST(ModelIOTest, KeepsNonZeroBiases) {
    TempFile file("test_biases.model");
    Network original({3, 2}, 1);
    original.layers()[0].setBiases(Matrix{{0.125}, {-3.5}});
    modelio::save(original, file.path);

    Network loaded = modelio::load(file.path);
    EXPECT_EQ(loaded.layers()[0].biases(), (Matrix{{0.125}, {-3.5}}));
}

TEST(ModelIOTest, KeepsSigmoidAndDeeperNetworks) {
    TempFile file("test_sigmoid.model");
    Network original({6, 5, 4, 3}, 2, Activation::Sigmoid);
    modelio::save(original, file.path);

    Network loaded = modelio::load(file.path);
    ASSERT_EQ(loaded.layers().size(), 3u);
    EXPECT_EQ(loaded.layers()[0].activation(), Activation::Sigmoid);
    EXPECT_EQ(loaded.layers()[1].activation(), Activation::Sigmoid);
    EXPECT_EQ(loaded.layers()[2].activation(), Activation::Softmax);
    EXPECT_EQ(loaded.forward(Matrix(6, 1, 0.5)), original.forward(Matrix(6, 1, 0.5)));
}

TEST(ModelIOTest, MissingFileThrows) {
    EXPECT_THROW(modelio::load("no_such_model.model"), std::runtime_error);
}

TEST(ModelIOTest, WrongFileThrows) {
    TempFile file("test_wrong.model");
    std::ofstream(file.path) << "this is not a model\n";
    EXPECT_THROW(modelio::load(file.path), std::runtime_error);
}

TEST(ModelIOTest, CutOffFileThrows) {
    TempFile file("test_cut.model");
    std::ofstream(file.path) << "NEURALNET 1\nsizes 2 3 2\nhidden relu\n0.1 0.2\n";
    EXPECT_THROW(modelio::load(file.path), std::runtime_error);
}