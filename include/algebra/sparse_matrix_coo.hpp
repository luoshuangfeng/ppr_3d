#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace wfem {

// Assembly accumulates duplicate entries. compress() sorts and sums them.
class sparse_matrix_coo {
public:
    struct entry {
        std::size_t row{0};
        std::size_t column{0};
        double value{0.0};
    };

    sparse_matrix_coo(const std::size_t rows, const std::size_t columns)
        : rows_(rows), columns_(columns) {
        if (rows_ == 0 || columns_ == 0) {
            throw std::invalid_argument("sparse_matrix_coo: matrix dimensions must be positive.");
        }
    }

    void reserve(const std::size_t count) { entries_.reserve(count); }

    void clear() noexcept {
        entries_.clear();
        compressed_ = false;
    }

    void add(const std::size_t row, const std::size_t column, const double value) {
        validate_index(row, column);

        if (!std::isfinite(value)) {
            throw std::invalid_argument("sparse_matrix_coo::add: value must be finite.");
        }

        if (value == 0.0) {
            return;
        }

        entries_.push_back({row, column, value});

        compressed_ = false;
    }

    void compress(const double drop_tolerance = 0.0) {
        if (!std::isfinite(drop_tolerance) || drop_tolerance < 0.0) {
            throw std::invalid_argument("sparse_matrix_coo::compress: invalid drop tolerance.");
        }

        std::sort(entries_.begin(), entries_.end(), [](const entry &lhs, const entry &rhs) {
            if (lhs.row != rhs.row) {
                return lhs.row < rhs.row;
            }

            return lhs.column < rhs.column;
        });
        std::size_t merged_size = 0;
        for (std::size_t read = 0; read < entries_.size(); ++read) {
            const entry current = entries_[read];
            if (merged_size > 0 && entries_[merged_size - 1].row == current.row &&
                entries_[merged_size - 1].column == current.column) {
                entries_[merged_size - 1].value += current.value;
            } else {
                entries_[merged_size++] = current;
            }
        }

        std::size_t kept_size = 0;
        for (std::size_t read = 0; read < merged_size; ++read) {
            const entry current = entries_[read];
            if (!std::isfinite(current.value)) {
                throw std::runtime_error("sparse_matrix_coo::compress: non-finite merged value.");
            }

            if (std::abs(current.value) > drop_tolerance) {
                entries_[kept_size++] = current;
            }
        }

        entries_.resize(kept_size);
        entries_.shrink_to_fit();
        compressed_ = true;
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
        return entries_.size();
    }

    [[nodiscard]]
    bool is_compressed() const noexcept {
        return compressed_;
    }

    [[nodiscard]]
    const std::vector<entry> &entries() const {
        require_compressed();
        return entries_;
    }

    [[nodiscard]]
    double value(const std::size_t row, const std::size_t column) const {
        validate_index(row, column);

        require_compressed();

        const entry target{row, column, 0.0};

        const auto iterator = std::lower_bound(entries_.begin(), entries_.end(), target,
                                               [](const entry &lhs, const entry &rhs) {
                                                   if (lhs.row != rhs.row) {
                                                       return lhs.row < rhs.row;
                                                   }

                                                   return lhs.column < rhs.column;
                                               });

        if (iterator != entries_.end() && iterator->row == row && iterator->column == column) {
            return iterator->value;
        }

        return 0.0;
    }

    [[nodiscard]]
    std::vector<double> multiply(const std::vector<double> &vector) const {
        require_compressed();

        if (vector.size() != columns_) {
            throw std::invalid_argument("sparse_matrix_coo::multiply: vector size mismatch.");
        }

        std::vector<double> result(rows_, 0.0);

        for (const entry &current : entries_) {
            result[current.row] += current.value * vector[current.column];
        }

        return result;
    }

    [[nodiscard]]
    std::vector<double> row_sums() const {
        require_compressed();

        std::vector<double> sums(rows_, 0.0);

        for (const entry &current : entries_) {
            sums[current.row] += current.value;
        }

        return sums;
    }

    [[nodiscard]]
    std::vector<double> diagonal() const {
        require_compressed();

        const std::size_t diagonal_size = std::min(rows_, columns_);

        std::vector<double> result(diagonal_size, 0.0);

        for (const entry &current : entries_) {
            if (current.row == current.column && current.row < diagonal_size) {
                result[current.row] = current.value;
            }
        }

        return result;
    }

    [[nodiscard]]
    bool is_symmetric(const double tolerance = 1.0e-12) const {
        require_compressed();

        if (rows_ != columns_) {
            return false;
        }

        if (!std::isfinite(tolerance) || tolerance < 0.0) {
            throw std::invalid_argument("sparse_matrix_coo::is_symmetric: invalid tolerance.");
        }

        for (const entry &current : entries_) {
            const double transpose_value = value(current.column, current.row);

            const double scale =
                std::max({1.0, std::abs(current.value), std::abs(transpose_value)});

            if (std::abs(current.value - transpose_value) > tolerance * scale) {
                return false;
            }
        }

        return true;
    }

    [[nodiscard]]
    bool all_values_finite() const noexcept {
        for (const entry &current : entries_) {
            if (!std::isfinite(current.value)) {
                return false;
            }
        }

        return true;
    }

private:
    std::size_t rows_{0};

    std::size_t columns_{0};

    std::vector<entry> entries_;

    bool compressed_{false};

    void validate_index(const std::size_t row, const std::size_t column) const {
        if (row >= rows_ || column >= columns_) {
            throw std::out_of_range("sparse_matrix_coo: matrix index is out of range.");
        }
    }

    void require_compressed() const {
        if (!compressed_) {
            throw std::logic_error("sparse_matrix_coo: call compress() before this operation.");
        }
    }
};

} // namespace wfem
