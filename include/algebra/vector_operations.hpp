#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace wfem {

inline void validate_same_vector_size(const std::vector<double> &lhs,
                                      const std::vector<double> &rhs,
                                      const char *operation_name) {
    if (lhs.size() != rhs.size()) {
        throw std::invalid_argument(std::string(operation_name) + ": vector size mismatch.");
    }
}

[[nodiscard]]
inline double dot_product(const std::vector<double> &lhs, const std::vector<double> &rhs) {
    validate_same_vector_size(lhs, rhs, "dot_product");

    double result = 0.0;

    for (std::size_t index = 0; index < lhs.size(); ++index) {
        result += lhs[index] * rhs[index];
    }

    if (!std::isfinite(result)) {
        throw std::runtime_error("dot_product: non-finite result.");
    }

    return result;
}

[[nodiscard]]
inline double l2_norm(const std::vector<double> &vector) {
    const double squared_norm = dot_product(vector, vector);

    return std::sqrt(squared_norm);
}

inline void axpy(const double alpha, const std::vector<double> &x, std::vector<double> &y) {
    validate_same_vector_size(x, y, "axpy");

    if (!std::isfinite(alpha)) {
        throw std::invalid_argument("axpy: alpha must be finite.");
    }

    for (std::size_t index = 0; index < y.size(); ++index) {
        y[index] += alpha * x[index];
    }
}

[[nodiscard]]
inline std::vector<double> subtract(const std::vector<double> &lhs,
                                    const std::vector<double> &rhs) {
    validate_same_vector_size(lhs, rhs, "subtract");

    std::vector<double> result(lhs.size(), 0.0);

    for (std::size_t index = 0; index < lhs.size(); ++index) {
        result[index] = lhs[index] - rhs[index];
    }

    return result;
}

[[nodiscard]]
inline bool all_finite(const std::vector<double> &vector) noexcept {
    for (const double value : vector) {
        if (!std::isfinite(value)) {
            return false;
        }
    }

    return true;
}

} // namespace wfem
