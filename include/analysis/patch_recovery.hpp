#pragma once

#include "analysis/quadratic_basis.hpp"
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

namespace wfem {

// Each patch contains 3 x 3 x 3 cubes. Its reflection is taken about
// the evaluation midpoint. Only free edges can be marked one-sided.
class patch_recovery {
public:
    using V = std::array<double, 3>;
    using I = std::array<int, 3>;
    using B = std::array<V, 3>;
    using Coefficients = compatible_field_fit::Row;
    struct Result {
        std::vector<V> original;
        std::vector<V> paired;
    };

    patch_recovery(const tetrahedron_mesh &mesh,
                   const tetrahedron_p1_nedelec_basis &basis,
                   int family)
        : mesh_(mesh), basis_(basis), family_(family), n_(mesh.structured_subdivisions()),
          h_(mesh.structured_cell_size()) {
        if (n_ < 3 || (family_ != 1 && family_ != 2))
            throw std::invalid_argument("PPR requires n>=3 and family 1 or 2");
        for (std::size_t node = 0; node < mesh.number_of_nodes(); ++node) {
            const I logical = ppr_detail::logical(static_cast<int>(node), n_);
            const auto point = mesh.node()[node];
            if (std::max({std::abs(point.x - h_ * logical[0]), std::abs(point.y - h_ * logical[1]),
                          std::abs(point.z - h_ * logical[2])}) > 1e-12)
                throw std::invalid_argument("This example requires a uniform Kuhn mesh");
        }
        const auto &topology = basis_.topology();
        lookup_.resize(mesh.number_of_nodes());
        for (auto &row : lookup_)
            row.fill(-1);
        original_low_.resize(topology.number_of_edges());
        reflected_low_.resize(topology.number_of_edges());
        one_sided_.assign(topology.number_of_edges(), false);
        for (std::size_t edge = 0; edge < topology.number_of_edges(); ++edge) {
            const auto nodes = topology.edge_nodes(edge);
            const I a = ppr_detail::logical(nodes[0], n_);
            const I b = ppr_detail::logical(nodes[1], n_);
            int mask = 0;
            for (int axis = 0; axis < 3; ++axis)
                mask |= (b[axis] - a[axis]) << axis;
            lookup_[nodes[0]][mask] = static_cast<int>(edge);
            I low{}, mirror{};
            bool can_pair = true;
            for (int axis = 0; axis < 3; ++axis) {
                const int owner = std::min(a[axis], n_ - 1);
                // Reflect the unclamped patch first. The clamped patch alone
                // supplies the original recovery when a pair does not fit.
                const int natural_low = owner - 1;
                low[axis] = std::clamp(natural_low, 0, n_ - 3);
                mirror[axis] = a[axis] + b[axis] - natural_low - 3;
                if (natural_low < 0 || natural_low > n_ - 3 || mirror[axis] < 0 ||
                    mirror[axis] > n_ - 3)
                    can_pair = false;
            }
            original_low_[edge] = low;
            reflected_low_[edge] = mirror;
            one_sided_[edge] = !topology.is_boundary_edge(edge) && !can_pair;
        }
        make_reference_fit();
    }

    bool is_one_sided(std::size_t edge) const { return one_sided_.at(edge); }
    int family() const { return family_; }
    // Face diagonal directions xy, xz, yz have bit masks 3, 5, 6.
    static double beta(const B &matrix, int mask) {
        const double s =
            matrix[0][1] - matrix[0][2] - matrix[1][0] + matrix[1][2] + matrix[2][0] - matrix[2][1];
        if (mask == 3) return s / 144.0 + (matrix[0][0] - matrix[1][1]) / 36.0;
        if (mask == 5) return s / 144.0 + (matrix[2][2] - matrix[0][0]) / 36.0;
        if (mask == 6) return s / 144.0 + (matrix[1][1] - matrix[2][2]) / 36.0;
        return 0.0;
    }

    int edge_mask(std::size_t edge) const {
        const auto nodes = basis_.topology().edge_nodes(edge);
        const I a = ppr_detail::logical(nodes[0], n_), b = ppr_detail::logical(nodes[1], n_);
        return (b[0] - a[0]) | ((b[1] - a[1]) << 1) | ((b[2] - a[2]) << 2);
    }

    Point3 midpoint(std::size_t edge) const {
        const auto nodes = basis_.topology().edge_nodes(edge);
        const auto a = mesh_.node()[nodes[0]], b = mesh_.node()[nodes[1]];
        return {(a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2};
    }

    Result recover(const std::vector<double> &edge_integrals) const {
        const std::size_t edges = basis_.number_of_dofs();
        if (edge_integrals.size() != edges) throw std::invalid_argument("D0 size mismatch");
        const int side = n_ - 2;
        std::vector<Coefficients> coefficients(static_cast<std::size_t>(side) * side * side);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int id = 0; id < side * side * side; ++id) {
            const I low{{id % side, (id / side) % side, id / (side * side)}};
            std::vector<double> data(reference_edges_.size());
            for (std::size_t r = 0; r < reference_edges_.size(); ++r) {
                const auto &ref = reference_edges_[r];
                I a{};
                for (int axis = 0; axis < 3; ++axis)
                    a[axis] = low[axis] + ref.start[axis];
                const int edge = lookup_[ppr_detail::node_id(a, n_)][ref.mask];
                data[r] = edge_integrals[edge] / (h_ * ref.normalizer);
            }
            coefficients[id] = fit_->solve(std::move(data), 1)[0];
        }
        Result result{std::vector<V>(edges), std::vector<V>(edges)};
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int edge = 0; edge < static_cast<int>(edges); ++edge) {
            if (basis_.topology().is_boundary_edge(edge)) continue;
            const auto point = midpoint(edge);
            const I low = original_low_[edge];
            result.original[edge] = evaluate(coefficients[patch_id(low)], low, point);
            result.paired[edge] = result.original[edge];
            if (!one_sided_[edge]) {
                const I mirror = reflected_low_[edge];
                const V second = evaluate(coefficients[patch_id(mirror)], mirror, point);
                for (int axis = 0; axis < 3; ++axis)
                    result.paired[edge][axis] = (result.original[edge][axis] + second[axis]) / 2;
            }
        }
        return result;
    }

    // This is h * Lambda_e(B). Three face-direction coefficients suffice,
    // because the frozen corrector is zero on axis and body-diagonal edges.
    V boundary_main_term(std::size_t edge, const B &matrix) const {
        if (!one_sided_.at(edge)) return V{};
        const auto low = original_low_[edge];
        const auto p = midpoint(edge);
        const V xi{{p.x / h_ - low[0] - 1.5, p.y / h_ - low[1] - 1.5, p.z / h_ - low[2] - 1.5}};
        V value{};
        constexpr int masks[3] = {3, 5, 6};
        for (int k = 0; k < 3; ++k) {
            const auto &coefficient = frozen_coefficients_[k];
            const V response = ppr_detail::field_curl(coefficient, xi, 1.0);
            const double scale = h_ * beta(matrix, masks[k]);
            for (int axis = 0; axis < 3; ++axis)
                value[axis] += scale * response[axis];
        }
        return value;
    }

private:
    struct ReferenceEdge {
        I start;
        int mask;
        double normalizer;
    };
    const tetrahedron_mesh &mesh_;
    const tetrahedron_p1_nedelec_basis &basis_;
    int family_, n_;
    double h_;
    std::vector<std::array<int, 8>> lookup_;
    std::vector<I> original_low_, reflected_low_;
    std::vector<unsigned char> one_sided_;
    std::vector<ReferenceEdge> reference_edges_;
    std::unique_ptr<compatible_field_fit> fit_;
    std::vector<Coefficients> frozen_coefficients_;

    int patch_id(I low) const {
        const int side = n_ - 2;
        return low[0] + side * (low[1] + side * low[2]);
    }

    V evaluate(const Coefficients &coefficients, I low, Point3 p) const {
        const V xi{{p.x / h_ - low[0] - 1.5, p.y / h_ - low[1] - 1.5, p.z / h_ - low[2] - 1.5}};
        return ppr_detail::field_curl(coefficients, xi, h_);
    }

    void make_reference_fit() {
        std::vector<Coefficients> rows;
        std::vector<std::pair<int, int>> endpoints;
        std::vector<double> scales;
        const Point3 center{1.5, 1.5, 1.5};
        for (int z = 0; z <= 3; ++z)
            for (int y = 0; y <= 3; ++y)
                for (int x = 0; x <= 3; ++x)
                    for (int mask = 1; mask < 8; ++mask) {
                        const I d{{mask & 1, (mask >> 1) & 1, (mask >> 2) & 1}};
                        if (x + d[0] > 3 || y + d[1] > 3 || z + d[2] > 3) continue;
                        const double length = std::sqrt(static_cast<double>(d[0] + d[1] + d[2]));
                        const double normalizer = family_ == 1 ? length : 1.0;
                        const Point3 a{double(x), double(y), double(z)},
                            b{double(x + d[0]), double(y + d[1]), double(z + d[2])};
                        auto row = ppr_detail::field_row(a, b, center, 1.0);
                        for (auto &v : row)
                            v *= length / normalizer;
                        rows.push_back(row);
                        endpoints.emplace_back(x + 4 * (y + 4 * z),
                                               x + d[0] + 4 * (y + d[1] + 4 * (z + d[2])));
                        scales.push_back(1.0 / normalizer);
                        reference_edges_.push_back({{{x, y, z}}, mask, normalizer});
                    }
        fit_ = std::make_unique<compatible_field_fit>(rows, endpoints, scales, 64);
        if (fit_->rank != 30) throw std::runtime_error("rank deficient reference PPR");
        // Tabulate the response to one unit of edge data per face direction.
        std::vector<double> frozen(reference_edges_.size() * 3);
        constexpr int masks[3] = {3, 5, 6};
        for (std::size_t row = 0; row < reference_edges_.size(); ++row)
            for (int k = 0; k < 3; ++k)
                if (reference_edges_[row].mask == masks[k])
                    frozen[3 * row + k] = 1.0 / reference_edges_[row].normalizer;
        frozen_coefficients_ = fit_->solve(std::move(frozen), 3);
    }
};
} // namespace wfem
