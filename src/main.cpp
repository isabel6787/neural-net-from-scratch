#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#include "MnistLoader.h"
#include "ModelIO.h"
#include "Network.h"
#include "Trainer.h"

// Milestone 4 demo:
//   - If a saved model exists, load it (takes a moment).
//   - If not, train a new one (takes a few minutes) and save it for next time.
//   - Either way, test it and show the network's guess for one image.
// To train from scratch again, delete mnist.model.
int main() {
    const std::string modelPath = "mnist.model";

    try {
        std::cout << "Loading MNIST test set...\n";
        std::vector<Sample> test = loadMnist("data/t10k-images-idx3-ubyte",
                                             "data/t10k-labels-idx1-ubyte");

        const bool haveSavedModel = std::ifstream(modelPath).good();
        Network net = haveSavedModel ? modelio::load(modelPath)
                                     : Network({784, 128, 10});

        if (haveSavedModel) {
            std::cout << "Loaded the trained model from " << modelPath << "\n\n";
        } else {
            std::cout << "No saved model found, so training a new one.\n";
            std::vector<Sample> train = loadMnist("data/train-images-idx3-ubyte",
                                                  "data/train-labels-idx1-ubyte");
            std::cout << "Loaded " << train.size() << " training images.\n\n";

            TrainingConfig config;
            config.epochs = 5;
            config.batchSize = 32;
            config.learningRate = 0.1;

            std::cout << "Training: " << config.epochs << " epochs, batch size "
                      << config.batchSize << ", learning rate " << config.learningRate << "\n";
            Trainer trainer(net, config);
            trainer.train(train, test, &std::cout);

            modelio::save(net, modelPath);
            std::cout << "\nSaved the trained model to " << modelPath << "\n\n";
        }

        std::cout << std::fixed << std::setprecision(2)
                  << "Test accuracy: " << net.accuracy(test) * 100.0 << "%\n\n";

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