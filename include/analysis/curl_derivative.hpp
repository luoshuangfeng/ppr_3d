#pragma once

#include "mesh/tetrahedron_mesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace wfem {

// D(Pi_2 curl E_h), with its trace removed.  The fit uses an axis-aligned
// cube contained in [0,1]^3, including for points on a face, edge or corner.
// Thirty prefix-sum channels contain exact integrals of the piecewise
// constant input against physical monomials through degree two.  Construction
// costs O(number_of_cells); each evaluation costs O(1), independent of width.
class curl_derivative {
public:
    using vector3 = std::array<double, 3>;
    using matrix3 = std::array<vector3, 3>;

    curl_derivative(const tetrahedron_mesh &mesh,
                    const std::vector<vector3> &cell_curls,
                    int width_cubes = 0)
        : n_(mesh.structured_subdivisions()) {
        if (n_ <= 0 || width_cubes < 0)
            throw std::invalid_argument(
                "derivative requires a structured Kuhn mesh and nonnegative width");
        const auto n = static_cast<std::size_t>(n_);
        side_ = n + 1;
        if (side_ > std::numeric_limits<std::size_t>::max() / side_ / side_)
            throw std::length_error("derivative prefix grid is too large");
        if (mesh.number_of_nodes() != side_ * side_ * side_ ||
            mesh.number_of_cells() != 6 * n * n * n || cell_curls.size() != mesh.number_of_cells())
            throw std::invalid_argument("derivative mesh or cell-curl count mismatch");

        width_ =
            width_cubes == 0
                ? std::max(3, static_cast<int>(std::ceil(std::pow(static_cast<double>(n_), 0.75))))
                : width_cubes;
        width_ = std::min(n_, width_);
        h_ = 1.0 / static_cast<double>(n_);
        H_ = width_ * h_;
        prefix_.resize(side_ * side_ * side_);

        for (std::size_t id = 0; id < mesh.number_of_nodes(); ++id) {
            const auto logical = logical_node(id);
            const auto p = mesh.node()[id];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
                std::max({std::abs(p.x - h_ * logical[0]), std::abs(p.y - h_ * logical[1]),
                          std::abs(p.z - h_ * logical[2])}) > 1e-12)
                throw std::invalid_argument("derivative requires unperturbed Cartesian nodes");
        }

        // A global constant has zero recovered derivative. Removing one input
        // value before summation makes constant inputs exactly zero and reduces
        // cancellation when the field has a large constant background.
        const vector3 reference = cell_curls.front();
        for (const double value : reference)
            if (!std::isfinite(value))
                throw std::invalid_argument("derivative input contains a nonfinite curl");
        std::vector<unsigned char> cube_counts(n * n * n, 0);
        for (std::size_t k = 0; k < mesh.number_of_cells(); ++k) {
            std::array<int, 3> lo{{n_, n_, n_}}, hi{{0, 0, 0}};
            std::array<vector3, 4> points{};
            vector3 sum{};
            std::array<std::array<double, 3>, 3> products{};
            for (int v = 0; v < 4; ++v) {
                const int id = mesh.cell()[k].v[v];
                if (id < 0 || static_cast<std::size_t>(id) >= mesh.number_of_nodes())
                    throw std::invalid_argument("derivative cell has an invalid node");
                const auto logical = logical_node(static_cast<std::size_t>(id));
                const auto p = mesh.node()[id];
                points[v] = {{p.x, p.y, p.z}};
                for (int i = 0; i < 3; ++i) {
                    lo[i] = std::min(lo[i], logical[i]);
                    hi[i] = std::max(hi[i], logical[i]);
                    sum[i] += points[v][i];
                    for (int j = 0; j < 3; ++j)
                        products[i][j] += points[v][i] * points[v][j];
                }
            }
            for (int i = 0; i < 3; ++i)
                if (lo[i] < 0 || hi[i] >= n_ + 1 || hi[i] - lo[i] != 1)
                    throw std::invalid_argument(
                        "derivative cell crosses Cartesian cube boundaries");
            const double volume = tetrahedron_volume(points);
            if (std::abs(volume - h_ * h_ * h_ / 6.0) > 1e-10 * h_ * h_ * h_)
                throw std::invalid_argument("derivative requires six Kuhn tetrahedra per cube");
            auto &count = cube_counts[static_cast<std::size_t>(lo[0]) +
                                      n * (static_cast<std::size_t>(lo[1]) + n * lo[2])];
            if (++count > 6)
                throw std::invalid_argument("derivative cube contains too many tetrahedra");

            // Exact tetrahedral means: E[x_i x_j]=(sum(x_i) sum(x_j)
            // + sum_v(x_vi x_vj))/20. Monomial order: 1,x,y,z,x2,y2,z2,xy,xz,yz.
            std::array<double, 10> moments{
                {volume, volume * sum[0] / 4, volume * sum[1] / 4, volume * sum[2] / 4}};
            for (int i = 0; i < 3; ++i)
                moments[4 + i] = volume * (sum[i] * sum[i] + products[i][i]) / 20;
            moments[7] = volume * (sum[0] * sum[1] + products[0][1]) / 20;
            moments[8] = volume * (sum[0] * sum[2] + products[0][2]) / 20;
            moments[9] = volume * (sum[1] * sum[2] + products[1][2]) / 20;
            auto &bucket = prefix_[index(lo[0] + 1, lo[1] + 1, lo[2] + 1)];
            for (int c = 0; c < 3; ++c) {
                if (!std::isfinite(cell_curls[k][c]))
                    throw std::invalid_argument("derivative input contains a nonfinite curl");
                for (int m = 0; m < 10; ++m)
                    bucket[10 * c + m] += (cell_curls[k][c] - reference[c]) * moments[m];
            }
        }
        for (const auto count : cube_counts)
            if (count != 6)
                throw std::invalid_argument(
                    "derivative cube has an incomplete tetrahedral partition");
        // Three separable prefix passes avoid alternating-sum construction.
        for (int axis = 0; axis < 3; ++axis)
            for (int k = 1; k <= n_; ++k)
                for (int j = 1; j <= n_; ++j)
                    for (int i = 1; i <= n_; ++i) {
                        std::array<int, 3> previous{{i, j, k}};
                        --previous[axis];
                        auto &dst = prefix_[index(i, j, k)];
                        const auto &src = prefix_[index(previous[0], previous[1], previous[2])];
                        for (int m = 0; m < 30; ++m)
                            dst[m] += src[m];
                    }
    }

    [[nodiscard]] int width_cubes() const noexcept { return width_; }
    [[nodiscard]] double physical_width() const noexcept { return H_; }

    [[nodiscard]] matrix3 evaluate(Point3 p) const {
        vector3 point{{p.x, p.y, p.z}};
        std::array<int, 3> lo{};
        std::array<long double, 3> center{}, xi{};
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(point[i]) || point[i] < -1e-12 || point[i] > 1 + 1e-12)
                throw std::out_of_range("derivative evaluation point is outside the unit cube");
            point[i] = std::clamp(point[i], 0.0, 1.0);
            lo[i] = std::clamp(static_cast<int>(std::floor(n_ * point[i] - 0.5 * width_)), 0,
                               n_ - width_);
            center[i] = (static_cast<long double>(lo[i]) + 0.5L * width_) / n_;
            xi[i] = (static_cast<long double>(point[i]) - center[i]) / H_;
        }
        const auto raw = box_moments(lo);
        const long double inv_volume = 1.0L / (static_cast<long double>(H_) * H_ * H_);
        const long double inv_H = 1.0L / H_;
        matrix3 derivative{};
        for (int c = 0; c < 3; ++c) {
            std::array<long double, 10> mean{};
            for (int m = 0; m < 10; ++m)
                mean[m] = raw[10 * c + m] * inv_volume;
            std::array<long double, 3> linear{}, square{};
            for (int i = 0; i < 3; ++i) {
                linear[i] = 12 * (mean[1 + i] - center[i] * mean[0]) * inv_H;
                square[i] =
                    180 *
                    ((mean[4 + i] - 2 * center[i] * mean[1 + i] + center[i] * center[i] * mean[0]) *
                         inv_H * inv_H -
                     mean[0] / 12);
            }
            const auto mixed = [&](int i, int j, int m) {
                return 144 *
                       (mean[m] - center[i] * mean[1 + j] - center[j] * mean[1 + i] +
                        center[i] * center[j] * mean[0]) *
                       inv_H * inv_H;
            };
            const long double xy = mixed(0, 1, 7), xz = mixed(0, 2, 8), yz = mixed(1, 2, 9);
            derivative[c][0] = static_cast<double>(
                (linear[0] + 2 * square[0] * xi[0] + xy * xi[1] + xz * xi[2]) * inv_H);
            derivative[c][1] = static_cast<double>(
                (linear[1] + 2 * square[1] * xi[1] + xy * xi[0] + yz * xi[2]) * inv_H);
            derivative[c][2] = static_cast<double>(
                (linear[2] + 2 * square[2] * xi[2] + xz * xi[0] + yz * xi[1]) * inv_H);
        }
        const double third_trace = (derivative[0][0] + derivative[1][1] + derivative[2][2]) / 3;
        for (int i = 0; i < 3; ++i)
            derivative[i][i] -= third_trace;
        return derivative;
    }

private:
    using channels = std::array<double, 30>;
    int n_ = 0, width_ = 0;
    std::size_t side_ = 0;
    double h_ = 0, H_ = 0;
    std::vector<channels> prefix_;

    [[nodiscard]] std::size_t index(int i, int j, int k) const noexcept {
        return static_cast<std::size_t>(i) + side_ * (static_cast<std::size_t>(j) + side_ * k);
    }
    [[nodiscard]] std::array<int, 3> logical_node(std::size_t id) const noexcept {
        return {{static_cast<int>(id % side_), static_cast<int>((id / side_) % side_),
                 static_cast<int>(id / (side_ * side_))}};
    }
    [[nodiscard]] std::array<long double, 30> box_moments(const std::array<int, 3> &lo) const {
        std::array<long double, 30> out{};
        for (int mask = 0; mask < 8; ++mask) {
            const int i = lo[0] + ((mask & 1) ? width_ : 0);
            const int j = lo[1] + ((mask & 2) ? width_ : 0);
            const int k = lo[2] + ((mask & 4) ? width_ : 0);
            const int high_count = !!(mask & 1) + !!(mask & 2) + !!(mask & 4);
            const int sign = (high_count % 2) ? 1 : -1;
            const auto &value = prefix_[index(i, j, k)];
            for (int m = 0; m < 30; ++m)
                out[m] += sign * static_cast<long double>(value[m]);
        }
        return out;
    }
    [[nodiscard]] static double tetrahedron_volume(const std::array<vector3, 4> &p) {
        vector3 a{}, b{}, c{};
        for (int i = 0; i < 3; ++i) {
            a[i] = p[1][i] - p[0][i];
            b[i] = p[2][i] - p[0][i];
            c[i] = p[3][i] - p[0][i];
        }
        return std::abs(a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) +
                        a[2] * (b[0] * c[1] - b[1] * c[0])) /
               6;
    }
};

} // namespace wfem
