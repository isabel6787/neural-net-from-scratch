#include "Matrix.h"

#include <algorithm>
#include <cmath>
#include <ostream>
#include <stdexcept>
#include <string>

// Creating matrices 

Matrix::Matrix(std::size_t rows, std::size_t cols, double fill)
    : rows_(rows), cols_(cols), data_(rows * cols, fill) {}

Matrix::Matrix(std::initializer_list<std::initializer_list<double>> values) {
    rows_ = values.size();
    cols_ = rows_ == 0 ? 0 : values.begin()->size();
    data_.reserve(rows_ * cols_);
    for (const auto& row : values) {
        if (row.size() != cols_) {
            throw std::invalid_argument("Matrix: every row must have the same length");
        }
        data_.insert(data_.end(), row.begin(), row.end());
    }
}

Matrix Matrix::zeros(std::size_t rows, std::size_t cols) {
    return Matrix(rows, cols, 0.0);
}

Matrix Matrix::identity(std::size_t n) {
    Matrix m(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) m(i, i) = 1.0;
    return m;
}

Matrix Matrix::randomXavier(std::size_t rows, std::size_t cols, std::mt19937& rng) {
    // Keeps starting weights small so the signal doesn't explode or vanish.
    const double limit = std::sqrt(6.0 / static_cast<double>(rows + cols));
    std::uniform_real_distribution<double> dist(-limit, limit);
    Matrix m(rows, cols);
    for (double& value : m.data_) value = dist(rng);
    return m;
}

// Element access 

double& Matrix::operator()(std::size_t r, std::size_t c) {
    if (r >= rows_ || c >= cols_) throw std::out_of_range("Matrix: index out of range");
    return data_[r * cols_ + c];
}

double Matrix::operator()(std::size_t r, std::size_t c) const {
    if (r >= rows_ || c >= cols_) throw std::out_of_range("Matrix: index out of range");
    return data_[r * cols_ + c];
}

// Math operators 

void Matrix::requireSameShape(const Matrix& other, const char* op) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::invalid_argument(
            std::string("Matrix ") + op + ": shapes do not match (" +
            std::to_string(rows_) + "x" + std::to_string(cols_) + " vs " +
            std::to_string(other.rows_) + "x" + std::to_string(other.cols_) + ")");
    }
}

Matrix& Matrix::operator+=(const Matrix& other) {
    requireSameShape(other, "+");
    for (std::size_t i = 0; i < data_.size(); ++i) data_[i] += other.data_[i];
    return *this;
}

Matrix& Matrix::operator-=(const Matrix& other) {
    requireSameShape(other, "-");
    for (std::size_t i = 0; i < data_.size(); ++i) data_[i] -= other.data_[i];
    return *this;
}

Matrix& Matrix::operator*=(double scalar) {
    for (double& value : data_) value *= scalar;
    return *this;
}

Matrix Matrix::operator+(const Matrix& other) const {
    Matrix result = *this;
    result += other;
    return result;
}

Matrix Matrix::operator-(const Matrix& other) const {
    Matrix result = *this;
    result -= other;
    return result;
}

Matrix Matrix::operator*(double scalar) const {
    Matrix result = *this;
    result *= scalar;
    return result;
}

Matrix operator*(double scalar, const Matrix& m) {
    return m * scalar;
}

Matrix Matrix::operator*(const Matrix& other) const {
    // (A is n x m) * (B is m x p) = (C is n x p)
    if (cols_ != other.rows_) {
        throw std::invalid_argument(
            "Matrix *: inner sizes do not match (" +
            std::to_string(rows_) + "x" + std::to_string(cols_) + " * " +
            std::to_string(other.rows_) + "x" + std::to_string(other.cols_) + ")");
    }
    Matrix result(rows_, other.cols_, 0.0);
    // i-k-j loop order reads memory in a straight line, which is much faster
    for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t k = 0; k < cols_; ++k) {
            const double a = data_[i * cols_ + k];
            for (std::size_t j = 0; j < other.cols_; ++j) {
                result.data_[i * other.cols_ + j] += a * other.data_[k * other.cols_ + j];
            }
        }
    }
    return result;
}

bool Matrix::operator==(const Matrix& other) const {
    return rows_ == other.rows_ && cols_ == other.cols_ && data_ == other.data_;
}

// Some other operations 

Matrix Matrix::transpose() const {
    Matrix result(cols_, rows_);
    for (std::size_t r = 0; r < rows_; ++r)
        for (std::size_t c = 0; c < cols_; ++c)
            result.data_[c * rows_ + r] = data_[r * cols_ + c];
    return result;
}

Matrix Matrix::hadamard(const Matrix& other) const {
    requireSameShape(other, "hadamard");
    Matrix result = *this;
    for (std::size_t i = 0; i < data_.size(); ++i) result.data_[i] *= other.data_[i];
    return result;
}

Matrix Matrix::apply(const std::function<double(double)>& f) const {
    Matrix result = *this;
    for (double& value : result.data_) value = f(value);
    return result;
}

double Matrix::sum() const {
    double total = 0.0;
    for (double value : data_) total += value;
    return total;
}

std::size_t Matrix::argmax() const {
    if (data_.empty()) throw std::logic_error("Matrix argmax: matrix is empty");
    return static_cast<std::size_t>(
        std::max_element(data_.begin(), data_.end()) - data_.begin());
}

bool Matrix::approxEqual(const Matrix& other, double tolerance) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) return false;
    for (std::size_t i = 0; i < data_.size(); ++i)
        if (std::fabs(data_[i] - other.data_[i]) > tolerance) return false;
    return true;
}

std::ostream& operator<<(std::ostream& os, const Matrix& m) {
    for (std::size_t r = 0; r < m.rows(); ++r) {
        os << "[ ";
        for (std::size_t c = 0; c < m.cols(); ++c) os << m(r, c) << ' ';
        os << "]\n";
    }
    return os;
}