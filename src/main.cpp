#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "MnistLoader.h"
#include "ModelIO.h"
#include "Network.h"
#include "Trainer.h"

// Command-line interface:
//   nn_app train [epochs]     train a new network and save it
//   nn_app test               load the saved network and measure its accuracy
//   nn_app predict <index>    show one test image and the network's guess
//   nn_app mistakes [count]   show test images the network got wrong
//   nn_app help               show this list

namespace {

const std::string kModelPath = "mnist.model";
const std::string kTrainImages = "data/train-images-idx3-ubyte";
const std::string kTrainLabels = "data/train-labels-idx1-ubyte";
const std::string kTestImages = "data/t10k-images-idx3-ubyte";
const std::string kTestLabels = "data/t10k-labels-idx1-ubyte";

void printUsage() {
    std::cout << "Neural network from scratch: handwritten digit recognition\n\n"
              << "Usage:\n"
              << "  nn_app train [epochs]     train a new network (default 5 epochs) and save it\n"
              << "  nn_app test               measure the saved network's accuracy\n"
              << "  nn_app predict <index>    show test image <index> (0-9999) and the guess\n"
              << "  nn_app mistakes [count]   show test images the network got wrong (default 3)\n"
              << "  nn_app help               show this message\n";
}

// Turns text like "42" into a number, with a clear error for text like "abc".
int parseNumber(const std::string& text, const std::string& what) {
    try {
        std::size_t used = 0;
        const int value = std::stoi(text, &used);
        if (used != text.size()) throw std::invalid_argument(text);
        return value;
    } catch (const std::exception&) {
        throw std::invalid_argument(what + " must be a whole number, but got '" + text + "'");
    }
}

std::vector<Sample> loadTestSet() {
    return loadMnist(kTestImages, kTestLabels);
}

Network loadSavedModel() {
    if (!std::ifstream(kModelPath).good()) {
        throw std::runtime_error("No saved model found. Train one first with: nn_app train");
    }
    return modelio::load(kModelPath);
}

// Prints a bar for each digit, e.g.  7  ######################## 99.9%
void printConfidence(const Matrix& probabilities) {
    std::cout << "Confidence for each digit:\n";
    const std::size_t guess = probabilities.argmax();
    for (std::size_t d = 0; d < probabilities.rows(); ++d) {
        const double p = probabilities(d, 0);
        const int barLength = static_cast<int>(p * 40.0 + 0.5);
        std::cout << "  " << d << "  " << std::string(static_cast<std::size_t>(barLength), '#')
                  << ' ' << std::fixed << std::setprecision(1) << p * 100.0 << '%'
                  << (d == guess ? "   <- guess" : "") << '\n';
    }
}

// The commands

void commandTrain(int epochs) {
    if (epochs < 1) throw std::invalid_argument("epochs must be at least 1");

    std::cout << "Loading MNIST...\n";
    std::vector<Sample> train = loadMnist(kTrainImages, kTrainLabels);
    std::vector<Sample> test = loadTestSet();
    std::cout << "Loaded " << train.size() << " training and " << test.size()
              << " test images.\n\n";

    Network net({784, 128, 10});
    std::cout << std::fixed << std::setprecision(2)
              << "Accuracy before training: " << net.accuracy(test) * 100.0 << "%\n\n";

    TrainingConfig config;
    config.epochs = static_cast<std::size_t>(epochs);
    std::cout << "Training: " << config.epochs << " epochs, batch size " << config.batchSize
              << ", learning rate " << config.learningRate << "\n";
    Trainer trainer(net, config);
    auto history = trainer.train(train, test, &std::cout);

    modelio::save(net, kModelPath);
    std::cout << "\nAccuracy after training: " << std::setprecision(2)
              << history.back().testAccuracy * 100.0 << "%\n"
              << "Saved the trained model to " << kModelPath << '\n';
}

void commandTest() {
    std::vector<Sample> test = loadTestSet();
    Network net = loadSavedModel();

    std::size_t correct = 0;
    for (const Sample& s : test) {
        if (net.predict(s.image) == s.label) ++correct;
    }
    std::cout << "Correct: " << correct << " of " << test.size() << " test images\n"
              << "Accuracy: " << std::fixed << std::setprecision(2)
              << 100.0 * static_cast<double>(correct) / static_cast<double>(test.size()) << "%\n";
}

void commandPredict(int index) {
    std::vector<Sample> test = loadTestSet();
    if (index < 0 || index >= static_cast<int>(test.size())) {
        throw std::out_of_range("index must be between 0 and " + std::to_string(test.size() - 1));
    }
    Network net = loadSavedModel();

    const Sample& sample = test[static_cast<std::size_t>(index)];
    Matrix probabilities = net.forward(sample.image);
    const int guess = static_cast<int>(probabilities.argmax());

    std::cout << "Test image #" << index << ":\n" << asciiArt(sample.image) << '\n';
    printConfidence(probabilities);
    std::cout << "\nReal digit: " << sample.label << "\nNetwork's guess: " << guess
              << (guess == sample.label ? "  (correct!)" : "  (wrong)") << '\n';
}

void commandMistakes(int count) {
    if (count < 1) throw std::invalid_argument("count must be at least 1");
    std::vector<Sample> test = loadTestSet();
    Network net = loadSavedModel();

    int shown = 0;
    std::size_t totalWrong = 0;
    for (std::size_t i = 0; i < test.size(); ++i) {
        const int guess = net.predict(test[i].image);
        if (guess == test[i].label) continue;
        ++totalWrong;
        if (shown < count) {
            std::cout << "Test image #" << i << ": real digit " << test[i].label
                      << ", network guessed " << guess << '\n'
                      << asciiArt(test[i].image) << '\n';
            ++shown;
        }
    }
    std::cout << "The network got " << totalWrong << " of " << test.size()
              << " test images wrong.\n";
}

}  

int main(int argc, char* argv[]) {
    // argv[0] is the program's own name; argv[1] is the command; argv[2] is its number.
    const std::vector<std::string> args(argv + 1, argv + argc);

    try {
        if (args.empty() || args[0] == "help") {
            printUsage();
        } else if (args[0] == "train") {
            commandTrain(args.size() > 1 ? parseNumber(args[1], "epochs") : 5);
        } else if (args[0] == "test") {
            commandTest();
        } else if (args[0] == "predict") {
            if (args.size() < 2) throw std::invalid_argument("predict needs an image number, e.g. nn_app predict 42");
            commandPredict(parseNumber(args[1], "index"));
        } else if (args[0] == "mistakes") {
            commandMistakes(args.size() > 1 ? parseNumber(args[1], "count") : 3);
        } else {
            std::cerr << "Unknown command '" << args[0] << "'\n\n";
            printUsage();
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}