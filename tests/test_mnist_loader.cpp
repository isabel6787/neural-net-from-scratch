#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "MnistLoader.h"

// These tests build tiny fake MNIST files in the real IDX format,
// so they run without downloading the dataset.
namespace {

void writeBigEndian32(std::ofstream& out, std::uint32_t v) {
    const unsigned char bytes[4] = {
        static_cast<unsigned char>(v >> 24), static_cast<unsigned char>(v >> 16),
        static_cast<unsigned char>(v >> 8), static_cast<unsigned char>(v)};
    out.write(reinterpret_cast<const char*>(bytes), 4);
}

// Writes `count` images of size rows x cols; image i has every pixel = pixelValues[i].
void writeImages(const std::string& path, std::uint32_t magic,
                 const std::vector<unsigned char>& pixelValues,
                 std::uint32_t rows, std::uint32_t cols) {
    std::ofstream out(path, std::ios::binary);
    writeBigEndian32(out, magic);
    writeBigEndian32(out, static_cast<std::uint32_t>(pixelValues.size()));
    writeBigEndian32(out, rows);
    writeBigEndian32(out, cols);
    for (unsigned char value : pixelValues)
        for (std::uint32_t p = 0; p < rows * cols; ++p)
            out.put(static_cast<char>(value));
}

void writeLabels(const std::string& path, std::uint32_t magic,
                 const std::vector<unsigned char>& labels) {
    std::ofstream out(path, std::ios::binary);
    writeBigEndian32(out, magic);
    writeBigEndian32(out, static_cast<std::uint32_t>(labels.size()));
    for (unsigned char l : labels) out.put(static_cast<char>(l));
}

class MnistLoaderTest : public ::testing::Test {
protected:
    std::string images = "test_images.idx";
    std::string labels = "test_labels.idx";

    void SetUp() override {
        writeImages(images, 2051, {0, 255, 51}, 28, 28);
        writeLabels(labels, 2049, {7, 2, 1});
    }
    void TearDown() override {
        std::remove(images.c_str());
        std::remove(labels.c_str());
    }
};

}  // namespace

TEST_F(MnistLoaderTest, LoadsEverySample) {
    auto samples = loadMnist(images, labels);
    ASSERT_EQ(samples.size(), 3u);
    EXPECT_EQ(samples[0].label, 7);
    EXPECT_EQ(samples[1].label, 2);
    EXPECT_EQ(samples[2].label, 1);
}

TEST_F(MnistLoaderTest, ImagesAre784By1) {
    auto samples = loadMnist(images, labels);
    EXPECT_EQ(samples[0].image.rows(), 784u);
    EXPECT_EQ(samples[0].image.cols(), 1u);
}

TEST_F(MnistLoaderTest, PixelsScaledToZeroOne) {
    auto samples = loadMnist(images, labels);
    EXPECT_DOUBLE_EQ(samples[0].image(0, 0), 0.0);     // 0   -> 0.0
    EXPECT_DOUBLE_EQ(samples[1].image(500, 0), 1.0);   // 255 -> 1.0
    EXPECT_DOUBLE_EQ(samples[2].image(783, 0), 0.2);   // 51  -> 0.2
}

TEST_F(MnistLoaderTest, LimitReadsOnlySome) {
    auto samples = loadMnist(images, labels, 2);
    EXPECT_EQ(samples.size(), 2u);
}

TEST_F(MnistLoaderTest, MissingFileThrows) {
    EXPECT_THROW(loadMnist("no_such_file", labels), std::runtime_error);
}

TEST_F(MnistLoaderTest, SwappedFilesThrow) {
    // Passing the labels file as images (wrong magic number) must be caught.
    EXPECT_THROW(loadMnist(labels, images), std::runtime_error);
}

TEST(MnistLoaderMismatch, DifferentCountsThrow) {
    writeImages("mm_images.idx", 2051, {0, 0}, 28, 28);
    writeLabels("mm_labels.idx", 2049, {1, 2, 3});
    EXPECT_THROW(loadMnist("mm_images.idx", "mm_labels.idx"), std::runtime_error);
    std::remove("mm_images.idx");
    std::remove("mm_labels.idx");
}