#include "MnistLoader.h"

#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace {

// MNIST stores its numbers "big-endian" (most significant byte first),
// so we build each 32-bit number from its 4 bytes by hand.
std::uint32_t readBigEndian32(std::ifstream& in, const std::string& path) {
    unsigned char bytes[4];
    if (!in.read(reinterpret_cast<char*>(bytes), 4)) {
        throw std::runtime_error("MNIST: file ended too early: " + path);
    }
    return (std::uint32_t(bytes[0]) << 24) | (std::uint32_t(bytes[1]) << 16) |
           (std::uint32_t(bytes[2]) << 8) | std::uint32_t(bytes[3]);
}

std::ifstream openBinary(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("MNIST: could not open " + path +
                                 " (did you run the download script?)");
    }
    return in;
}

constexpr std::uint32_t kImagesMagic = 2051;  // marks an images file
constexpr std::uint32_t kLabelsMagic = 2049;  // marks a labels file

} 

std::vector<Sample> loadMnist(const std::string& imagesPath,
                              const std::string& labelsPath,
                              std::size_t limit) {
    std::ifstream images = openBinary(imagesPath);
    std::ifstream labels = openBinary(labelsPath);

    // Headers 
    if (readBigEndian32(images, imagesPath) != kImagesMagic)
        throw std::runtime_error("MNIST: not an images file: " + imagesPath);
    if (readBigEndian32(labels, labelsPath) != kLabelsMagic)
        throw std::runtime_error("MNIST: not a labels file: " + labelsPath);

    const std::uint32_t imageCount = readBigEndian32(images, imagesPath);
    const std::uint32_t rows = readBigEndian32(images, imagesPath);
    const std::uint32_t cols = readBigEndian32(images, imagesPath);
    const std::uint32_t labelCount = readBigEndian32(labels, labelsPath);

    if (imageCount != labelCount)
        throw std::runtime_error("MNIST: number of images and labels do not match");

    std::size_t count = imageCount;
    if (limit > 0 && limit < count) count = limit;

        // Data 
    const std::size_t pixels = static_cast<std::size_t>(rows) * cols;
    std::vector<unsigned char> buffer(pixels);
    std::vector<Sample> samples;
    samples.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        if (!images.read(reinterpret_cast<char*>(buffer.data()),
                         static_cast<std::streamsize>(pixels)))
            throw std::runtime_error("MNIST: images file ended too early: " + imagesPath);

        char labelByte = 0;
        if (!labels.read(&labelByte, 1))
            throw std::runtime_error("MNIST: labels file ended too early: " + labelsPath);

        Sample sample;
        sample.image = Matrix(pixels, 1);
        for (std::size_t p = 0; p < pixels; ++p) {
            sample.image(p, 0) = buffer[p] / 255.0;   // 0..255 -> 0.0..1.0
        }
        sample.label = static_cast<unsigned char>(labelByte);
        if (sample.label > 9)
            throw std::runtime_error("MNIST: label out of range in " + labelsPath);
        samples.push_back(std::move(sample));
    }
    return samples;
}

std::string asciiArt(const Matrix& image, std::size_t width) {
    const char* shades = " .:-=+*#%@";   // light to dark
    std::string out;
    for (std::size_t i = 0; i < image.rows(); ++i) {
        const double v = image(i, 0);
        const int level = static_cast<int>(v * 9.0 + 0.5);
        out += shades[level < 0 ? 0 : (level > 9 ? 9 : level)];
        if ((i + 1) % width == 0) out += '\n';
    }
    return out;
}