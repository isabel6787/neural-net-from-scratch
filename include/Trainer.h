#pragma once

#include <cstddef>
#include <iosfwd>
#include <random>
#include <vector>

#include "MnistLoader.h"
#include "Network.h"

// The settings for a training run.
struct TrainingConfig {
    std::size_t epochs = 5;        // how many times to go through all the training pictures
    std::size_t batchSize = 32;    // how many pictures to look at before each weight update
    double learningRate = 0.1;     // how big each step downhill is
    unsigned seed = 7;             // for shuffling, so runs are repeatable
};

// What happened in one epoch.
struct EpochResult {
    std::size_t epoch = 0;
    double averageLoss = 0.0;      // average mistake score on the training pictures
    double testAccuracy = 0.0;     // fraction right on the test pictures (0.0 - 1.0)
    double seconds = 0.0;          // how long the epoch took
};

// The teacher: shows the network pictures, measures its mistakes,
// and helps it adjust its weights with mini-batch gradient descent.
class Trainer {
public:
    Trainer(Network& network, TrainingConfig config);

    // One pass over all the training pictures, in a shuffled order.
    // Returns the average loss.
    double trainEpoch(const std::vector<Sample>& trainData);

    // Runs every epoch, checking test accuracy after each one.
    // Prints progress to `log` if it isn't null.
    std::vector<EpochResult> train(const std::vector<Sample>& trainData,
                                   const std::vector<Sample>& testData,
                                   std::ostream* log = nullptr);

private:
    Network& network_;
    TrainingConfig config_;
    std::vector<std::size_t> order_;   // shuffled order of the training pictures
    std::mt19937 rng_;
};