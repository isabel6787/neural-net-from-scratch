#include "Trainer.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <numeric>
#include <ostream>
#include <stdexcept>

#include "Loss.h"

Trainer::Trainer(Network& network, TrainingConfig config)
    : network_(network), config_(config), rng_(config.seed) {
    if (config_.batchSize == 0) throw std::invalid_argument("Trainer: batchSize must be > 0");
    if (config_.learningRate <= 0.0) throw std::invalid_argument("Trainer: learningRate must be > 0");
}

double Trainer::trainEpoch(const std::vector<Sample>& trainData) {
    if (trainData.empty()) return 0.0;

    // Shuffle the order every epoch, so the network can't memorize a pattern
    // in the order of the pictures.
    order_.resize(trainData.size());
    std::iota(order_.begin(), order_.end(), 0);
    std::shuffle(order_.begin(), order_.end(), rng_);

    double totalLoss = 0.0;
    for (std::size_t start = 0; start < order_.size(); start += config_.batchSize) {
        const std::size_t end = std::min(start + config_.batchSize, order_.size());

        network_.zeroGradients();
        for (std::size_t i = start; i < end; ++i) {
            const Sample& s = trainData[order_[i]];
            Matrix output = network_.forward(s.image);        // 1. guess
            totalLoss += loss::crossEntropy(output, s.label);  // 2. measure the mistake
            network_.backward(output, s.label);                // 3. find who to blame
        }
        network_.applyGradients(config_.learningRate, end - start);  // 4. adjust
    }
    return totalLoss / static_cast<double>(trainData.size());
}

std::vector<EpochResult> Trainer::train(const std::vector<Sample>& trainData,
                                        const std::vector<Sample>& testData,
                                        std::ostream* log) {
    std::vector<EpochResult> history;
    for (std::size_t epoch = 1; epoch <= config_.epochs; ++epoch) {
        auto start = std::chrono::steady_clock::now();

        EpochResult result;
        result.epoch = epoch;
        result.averageLoss = trainEpoch(trainData);
        result.testAccuracy = network_.accuracy(testData);
        result.seconds = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - start).count();
        history.push_back(result);

        if (log) {
            *log << "Epoch " << epoch << '/' << config_.epochs
                 << "  loss: " << std::fixed << std::setprecision(4) << result.averageLoss
                 << "  test accuracy: " << std::setprecision(2) << result.testAccuracy * 100.0
                 << "%  (" << std::setprecision(1) << result.seconds << " s)\n";
            log->flush();
        }
    }
    return history;
}