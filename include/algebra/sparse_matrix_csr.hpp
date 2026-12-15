#pragma once

#include "algebra/sparse_matrix_coo.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace wfem {

// Compressed rows for MINRES, with strictly increasing column indices.
class sparse_matrix_csr {
public:
    sparse_matrix_csr() = default;

    [[nodiscard]]
    static sparse_matrix_csr from_coo(const sparse_matrix_coo &coo) {
        if (!coo.is_compressed()) {
            throw std::invalid_argument(
                "sparse_matrix_csr::from_coo: COO matrix must be compressed.");
        }

        sparse_matrix_csr result(coo.rows(), coo.columns());

        const std::size_t nonzero_count = coo.nonzero_count();

        result.row_offsets_.assign(result.rows_ + 1, 0);

        result.column_indices_.resize(nonzero_count);

        result.values_.resize(nonzero_count);

        for (const sparse_matrix_coo::entry &current : coo.entries()) {
            ++result.row_offsets_.at(current.row + 1);
        }

        for (std::size_t row = 0; row < result.rows_; ++row) {
            result.row_offsets_[row + 1] += result.row_offsets_[row];
        }

        std::vector<std::size_t> cursor = result.row_offsets_;

        for (const sparse_matrix_coo::entry &current : coo.entries()) {
            const std::size_t position = cursor.at(current.row)++;

            result.column_indices_.at(position) = current.column;

            result.values_.at(position) = current.value;
        }

        result.validate_structure();

        return result;
    }

    [[nodiscard]]
    std::size_t rows() const noexcept {
        return rows_;
    }

    [[nodiscard]]
    std::size_t columns() const noexcept {
        return columns_;
    }

    [[nodiscard]]
    std::size_t nonzero_count() const noexcept {
        return values_.size();
    }

    [[nodiscard]]
    const std::vector<std::size_t> &row_offsets() const noexcept {
        return row_offsets_;
    }

    [[nodiscard]]
    const std::vector<std::size_t> &column_indices() const noexcept {
        return column_indices_;
    }

    [[nodiscard]]
    const std::vector<double> &values() const noexcept {
        return values_;
    }

    [[nodiscard]]
    bool is_compressed() const noexcept {
        return valid_;
    }

    [[nodiscard]]
    bool has_valid_structure() const noexcept {
        return is_valid();
    }

    [[nodiscard]]
    bool is_valid() const noexcept {
        if (!valid_) {
            return false;
        }

        try {
            validate_structure();
        } catch (...) {
            return false;
        }

        return true;
    }

    [[nodiscard]]
    double value(const std::size_t row, const std::size_t column) const {
        validate_index(row, column);

        require_valid();

        return value_unchecked(row, column);
    }

    [[nodiscard]]
    std::vector<double> multiply(const std::vector<double> &vector) const {
        require_valid();
        if (vector.size() != columns_)
            throw std::invalid_argument("sparse_matrix_csr::multiply: vector size mismatch.");
        std::vector<double> result(rows_, 0.0);
        int non_finite = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows_ >= 8192) reduction(| : non_finite)
#endif
        for (std::size_t row = 0; row < rows_; ++row) {
            double value = 0.0;
            for (std::size_t pos = row_offsets_[row]; pos < row_offsets_[row + 1]; ++pos)
                value += values_[pos] * vector[column_indices_[pos]];
            result[row] = value;
            if (!std::isfinite(value)) non_finite = 1;
        }
        if (non_finite) throw std::runtime_error("sparse_matrix_csr::multiply: non-finite result.");
        return result;
    }

    [[nodiscard]]
    std::vector<double> diagonal() const {
        require_valid();

        const std::size_t diagonal_size = std::min(rows_, columns_);

        std::vector<double> result(diagonal_size, 0.0);

        for (std::size_t row = 0; row < diagonal_size; ++row) {
            result[row] = value_unchecked(row, row);
        }

        return result;
    }

    [[nodiscard]]
    bool is_symmetric(const double tolerance = 1.0e-12) const {
        require_valid();

        if (rows_ != columns_) {
            return false;
        }

        if (!std::isfinite(tolerance) || tolerance < 0.0) {
            throw std::invalid_argument("sparse_matrix_csr::is_symmetric: invalid tolerance.");
        }

        for (std::size_t row = 0; row < rows_; ++row) {
            for (std::size_t position = row_offsets_[row]; position < row_offsets_[row + 1];
                 ++position) {
                const std::size_t column = column_indices_[position];

                const double transpose_value = value_unchecked(column, row);

                const double scale =
                    std::max({1.0, std::abs(values_[position]), std::abs(transpose_value)});

                if (std::abs(values_[position] - transpose_value) > tolerance * scale) {
                    return false;
                }
            }
        }

        return true;
    }

    [[nodiscard]]
    bool all_values_finite() const noexcept {
        for (const double current : values_) {
            if (!std::isfinite(current)) {
                return false;
            }
        }

        return true;
    }

private:
    double value_unchecked(std::size_t row, std::size_t column) const {
        const std::size_t begin = row_offsets_[row];

        const std::size_t end = row_offsets_[row + 1];

        const auto first = column_indices_.begin() + static_cast<std::ptrdiff_t>(begin);

        const auto last = column_indices_.begin() + static_cast<std::ptrdiff_t>(end);

        const auto iterator = std::lower_bound(first, last, column);

        if (iterator == last || *iterator != column) {
            return 0.0;
        }

        const std::size_t position = static_cast<std::size_t>(iterator - column_indices_.begin());

        return values_[position];
    }

    std::size_t rows_{0};

    std::size_t columns_{0};

    std::vector<std::size_t> row_offsets_;

    std::vector<std::size_t> column_indices_;

    std::vector<double> values_;

    bool valid_{false};

    sparse_matrix_csr(const std::size_t rows, const std::size_t columns)
        : rows_(rows), columns_(columns) {
        if (rows_ == 0 || columns_ == 0) {
            throw std::invalid_argument("sparse_matrix_csr: matrix dimensions must be positive.");
        }

        valid_ = true;
    }

    void validate_index(const std::size_t row, const std::size_t column) const {
        if (row >= rows_ || column >= columns_) {
            throw std::out_of_range("sparse_matrix_csr: matrix index is out of range.");
        }
    }

    void require_valid() const {
        if (!valid_ || row_offsets_.size() != rows_ + 1 ||
            column_indices_.size() != values_.size() || row_offsets_.empty() ||
            row_offsets_.front() != 0 || row_offsets_.back() != values_.size())
            throw std::logic_error("sparse_matrix_csr: matrix is not initialized.");
    }

    void validate_structure() const {
        if (!valid_) {
            throw std::logic_error("sparse_matrix_csr: invalid matrix state.");
        }

        if (row_offsets_.size() != rows_ + 1) {
            throw std::runtime_error("sparse_matrix_csr: row_offsets size mismatch.");
        }

        if (column_indices_.size() != values_.size()) {
            throw std::runtime_error("sparse_matrix_csr: column/value size mismatch.");
        }

        if (row_offsets_.front() != 0) {
            throw std::runtime_error("sparse_matrix_csr: first row offset must be zero.");
        }

        if (row_offsets_.back() != values_.size()) {
            throw std::runtime_error("sparse_matrix_csr: final row offset mismatch.");
        }

        for (std::size_t row = 0; row < rows_; ++row) {
            if (row_offsets_[row] > row_offsets_[row + 1]) {
                throw std::runtime_error("sparse_matrix_csr: row offsets are not monotone.");
            }

            bool has_previous_column = false;

            std::size_t previous_column = 0;

            for (std::size_t position = row_offsets_[row]; position < row_offsets_[row + 1];
                 ++position) {
                const std::size_t column = column_indices_[position];

                if (column >= columns_) {
                    throw std::runtime_error("sparse_matrix_csr: column index is out of range.");
                }

                if (has_previous_column && column <= previous_column) {
                    throw std::runtime_error(
                        "sparse_matrix_csr: columns are not strictly increasing.");
                }

                if (!std::isfinite(values_[position])) {
                    throw std::runtime_error("sparse_matrix_csr: non-finite matrix value.");
                }

                previous_column = column;

                has_previous_column = true;
            }
        }
    }
};

} // namespace wfem
