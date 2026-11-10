#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>

#include "Matrix.h"

// Creating matrices 

TEST(MatrixCreate, FillsWithValue) {
    Matrix m(2, 3, 7.0);
    EXPECT_EQ(m.rows(), 2u);
    EXPECT_EQ(m.cols(), 3u);
    for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t c = 0; c < 3; ++c)
            EXPECT_DOUBLE_EQ(m(r, c), 7.0);
}

TEST(MatrixCreate, FromNestedList) {
    Matrix m = {{1, 2}, {3, 4}, {5, 6}};
    EXPECT_EQ(m.rows(), 3u);
    EXPECT_EQ(m.cols(), 2u);
    EXPECT_DOUBLE_EQ(m(2, 1), 6.0);
}

TEST(MatrixCreate, RejectsRaggedRows) {
    EXPECT_THROW((Matrix{{1, 2}, {3}}), std::invalid_argument);
}

TEST(MatrixCreate, Identity) {
    Matrix expected = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    EXPECT_EQ(Matrix::identity(3), expected);
}

TEST(MatrixCreate, XavierStaysInRange) {
    std::mt19937 rng(42);   // fixed seed so the test is repeatable
    Matrix w = Matrix::randomXavier(30, 784, rng);
    const double limit = std::sqrt(6.0 / (30.0 + 784.0));
    for (std::size_t r = 0; r < w.rows(); ++r)
        for (std::size_t c = 0; c < w.cols(); ++c) {
            EXPECT_LE(w(r, c), limit);
            EXPECT_GE(w(r, c), -limit);
        }
}

// Element access 

TEST(MatrixAccess, ReadAndWrite) {
    Matrix m(2, 2);
    m(1, 0) = 9.5;
    EXPECT_DOUBLE_EQ(m(1, 0), 9.5);
}

TEST(MatrixAccess, OutOfRangeThrows) {
    Matrix m(2, 2);
    EXPECT_THROW(m(2, 0), std::out_of_range);
    EXPECT_THROW(m(0, 5), std::out_of_range);
}

// Arithmetic

TEST(MatrixMath, Add) {
    Matrix a = {{1, 2}, {3, 4}};
    Matrix b = {{10, 20}, {30, 40}};
    Matrix expected = {{11, 22}, {33, 44}};
    EXPECT_EQ(a + b, expected);
}

TEST(MatrixMath, Subtract) {
    Matrix a = {{5, 5}, {5, 5}};
    Matrix b = {{1, 2}, {3, 4}};
    Matrix expected = {{4, 3}, {2, 1}};
    EXPECT_EQ(a - b, expected);
}

TEST(MatrixMath, AddShapeMismatchThrows) {
    Matrix a(2, 2), b(2, 3);
    EXPECT_THROW(a + b, std::invalid_argument);
}

TEST(MatrixMath, ScalarMultiplyBothSides) {
    Matrix a = {{1, -2}, {3, 0}};
    Matrix expected = {{2, -4}, {6, 0}};
    EXPECT_EQ(a * 2.0, expected);
    EXPECT_EQ(2.0 * a, expected);
}

TEST(MatrixMath, InPlaceOperators) {
    Matrix a = {{1, 1}};
    a += Matrix{{2, 3}};
    a -= Matrix{{1, 1}};
    a *= 10.0;
    EXPECT_EQ(a, (Matrix{{20, 30}}));
}

//  Matrix multiplication

TEST(MatrixMultiply, KnownResult) {
    // Worked by hand: (2x3) * (3x2) = (2x2)
    Matrix a = {{1, 2, 3}, {4, 5, 6}};
    Matrix b = {{7, 8}, {9, 10}, {11, 12}};
    Matrix expected = {{58, 64}, {139, 154}};
    EXPECT_EQ(a * b, expected);
}

TEST(MatrixMultiply, MatrixTimesColumnVector) {
    // This is one layer's forward pass: W * x
    Matrix w = {{1, 2, 3}, {4, 5, 6}};
    Matrix x = {{1}, {0}, {2}};
    Matrix expected = {{7}, {16}};
    EXPECT_EQ(w * x, expected);
}

TEST(MatrixMultiply, IdentityChangesNothing) {
    Matrix a = {{1, 2}, {3, 4}, {5, 6}};
    EXPECT_EQ(a * Matrix::identity(2), a);
    EXPECT_EQ(Matrix::identity(3) * a, a);
}

TEST(MatrixMultiply, InnerSizeMismatchThrows) {
    Matrix a(2, 3), b(2, 3);
    EXPECT_THROW(a * b, std::invalid_argument);
}

//  Transpose, hadamard, apply 

TEST(MatrixOps, Transpose) {
    Matrix a = {{1, 2, 3}, {4, 5, 6}};
    Matrix expected = {{1, 4}, {2, 5}, {3, 6}};
    EXPECT_EQ(a.transpose(), expected);
}

TEST(MatrixOps, TransposeTwiceGivesOriginal) {
    Matrix a = {{1, 2, 3}, {4, 5, 6}};
    EXPECT_EQ(a.transpose().transpose(), a);
}

TEST(MatrixOps, Hadamard) {
    Matrix a = {{1, 2}, {3, 4}};
    Matrix b = {{2, 0}, {-1, 3}};
    Matrix expected = {{2, 0}, {-3, 12}};
    EXPECT_EQ(a.hadamard(b), expected);
}

TEST(MatrixOps, ApplyFunctionToEveryElement) {
    Matrix a = {{0, 1}};
    Matrix result = a.apply([](double v) { return 1.0 / (1.0 + std::exp(-v)); });  // sigmoid
    EXPECT_DOUBLE_EQ(result(0, 0), 0.5);
    EXPECT_NEAR(result(0, 1), 0.7310585786, 1e-9);
}

TEST(MatrixOps, SumAndArgmax) {
    Matrix scores = {{0.1}, {0.05}, {0.7}, {0.15}};
    EXPECT_NEAR(scores.sum(), 1.0, 1e-12);
    EXPECT_EQ(scores.argmax(), 2u);   // the network's "guess"
}

TEST(MatrixOps, ApproxEqual) {
    Matrix a = {{1.0, 2.0}};
    Matrix b = {{1.0 + 1e-12, 2.0 - 1e-12}};
    EXPECT_TRUE(a.approxEqual(b));
    EXPECT_FALSE(a.approxEqual(Matrix{{1.1, 2.0}}));
}