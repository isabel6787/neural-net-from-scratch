#include <exception>
#include <iomanip>
#include <iostream>

#include "MnistLoader.h"
#include "Network.h"
#include "Trainer.h"

// Milestone 3 demo:
//   1. load the 60,000 training images and 10,000 test images
//   2. check accuracy before training (about 10%, random guessing)
//   3. train with backpropagation and mini-batch gradient descent
//   4. check accuracy after training, and show the network's guess for one image
int main() {
    try {
        std::cout << "Loading MNIST...\n";
        std::vector<Sample> train = loadMnist("data/train-images-idx3-ubyte",
                                              "data/train-labels-idx1-ubyte");
        std::vector<Sample> test = loadMnist("data/t10k-images-idx3-ubyte",
                                             "data/t10k-labels-idx1-ubyte");
        std::cout << "Loaded " << train.size() << " training and "
                  << test.size() << " test images.\n\n";

        Network net({784, 128, 10});
        std::cout << std::fixed << std::setprecision(2)
                  << "Accuracy before training: " << net.accuracy(test) * 100.0 << "%\n\n";

        TrainingConfig config;
        config.epochs = 5;
        config.batchSize = 32;
        config.learningRate = 0.1;

        std::cout << "Training: " << config.epochs << " epochs, batch size "
                  << config.batchSize << ", learning rate " << config.learningRate << "\n";
        Trainer trainer(net, config);
        auto history = trainer.train(train, test, &std::cout);

        std::cout << "\nAccuracy after training: " << std::setprecision(2)
                  << history.back().testAccuracy * 100.0 << "%\n\n";

        // Show the same first test image as Milestone 2, now with a trained network.
        const Sample& first = test.front();
        Matrix probabilities = net.forward(first.image);
        std::cout << asciiArt(first.image) << '\n'
                  << "Real digit: " << first.label << '\n'
                  << "Network's guess: " << probabilities.argmax()
                  << " (" << std::setprecision(1)
                  << probabilities(probabilities.argmax(), 0) * 100.0 << "% sure)\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}