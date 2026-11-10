#include <chrono>
#include <exception>
#include <iomanip>
#include <iostream>

#include "MnistLoader.h"
#include "Network.h"

// Milestone 2 demo:
//   1. load the MNIST test images
//   2. build an untrained network (784 -> 128 -> 10)
//   3. show one image and the network's guess
//   4. measure accuracy, which should be about 10% (random guessing) until we train it
int main() {
    try {
        std::cout << "Loading MNIST test set...\n";
        std::vector<Sample> test = loadMnist("data/t10k-images-idx3-ubyte",
                                             "data/t10k-labels-idx1-ubyte");
        std::cout << "Loaded " << test.size() << " images.\n\n";

        Network net({784, 128, 10});

        const Sample& first = test.front();
        std::cout << asciiArt(first.image) << '\n';
        Matrix probabilities = net.forward(first.image);

        std::cout << "Real digit: " << first.label << '\n'
                  << "Network's guess: " << probabilities.argmax() << "\n\n"
                  << "Confidence for each digit:\n" << std::fixed << std::setprecision(3);
        for (std::size_t d = 0; d < 10; ++d) {
            std::cout << "  " << d << ": " << probabilities(d, 0) << '\n';
        }

        auto start = std::chrono::steady_clock::now();
        double acc = net.accuracy(test);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - start).count();

        std::cout << "\nAccuracy before training: " << std::setprecision(1)
                  << acc * 100.0 << "% (" << ms << " ms)\n"
                  << "About 10% is expected: the network is guessing randomly.\n"
                  << "Milestone 3 (backpropagation) will teach it.\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}