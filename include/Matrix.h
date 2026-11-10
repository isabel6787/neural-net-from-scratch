#pragma once

#include <cstddef>
#include <functional>
#include <initializer_list>
#include <iosfwd>
#include <random>
#include <vector>

// 2D grid flattened in a vector.
// Shapes: Input (784x1), Weights (out x in), Biases (out x 1)
class Matrix {
public:
    //  Creating matrices 
    Matrix() = default;                                    // empty 0 x 0
    Matrix(std::size_t rows, std::size_t cols, double fill = 0.0);
    Matrix(std::initializer_list<std::initializer_list<double>> values);

    static Matrix zeros(std::size_t rows, std::size_t cols);
    static Matrix identity(std::size_t n);
    // Random weights scaled for a layer's size (Xavier/Glorot init).
    static Matrix randomXavier(std::size_t rows, std::size_t cols, std::mt19937& rng);

    //  Size and element access 
    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }
    std::size_t size() const { return data_.size(); }

    double& operator()(std::size_t r, std::size_t c);
    double operator()(std::size_t r, std::size_t c) const;

    //  Math operators 
    Matrix operator+(const Matrix& other) const;   // element-wise add
    Matrix operator-(const Matrix& other) const;   // element-wise subtract
    Matrix operator*(const Matrix& other) const;   // matrix multiplication
    Matrix operator*(double scalar) const;         // multiply every element

    Matrix& operator+=(const Matrix& other);
    Matrix& operator-=(const Matrix& other);
    Matrix& operator*=(double scalar);

    bool operator==(const Matrix& other) const;
    bool operator!=(const Matrix& other) const { return !(*this == other); }

    //  Other operations the network needs 
    Matrix transpose() const;                          // flip rows and columns
    Matrix hadamard(const Matrix& other) const;        // element-wise multiply
    Matrix apply(const std::function<double(double)>& f) const;  // f on every element
    double sum() const;
    std::size_t argmax() const;                        // index of the largest value

    // True if every element is within `tolerance` of the other matrix.
    bool approxEqual(const Matrix& other, double tolerance = 1e-9) const;

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<double> data_;

    void requireSameShape(const Matrix& other, const char* op) const;
};

// Lets write 2.0 * m as well as m * 2.0
Matrix operator*(double scalar, const Matrix& m);

// Print a matrix, e.g. std::cout << m;
std::ostream& operator<<(std::ostream& os, const Matrix& m);