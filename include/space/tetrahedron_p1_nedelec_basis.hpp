#pragma once

#include "mesh/tetrahedron_edge_topology.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace wfem {

/**
 * @brief Lowest-order first-family Nedelec edge element on affine tetrahedra.
 *
 * On the reference tetrahedron (0,0,0),(1,0,0),(0,1,0),(0,0,1), the six
 * basis functions are
 *
 *     N_ij = lambda_i grad(lambda_j) - lambda_j grad(lambda_i),
 *
 * for local edges (01),(02),(03),(12),(13),(23).  Their line integral on the
 * corresponding oriented edge is one.  Physical fields use the covariant
 * Piola map N=J^{-T} N_hat; curls use curl N = J curl(N_hat)/det(J).
 */
class tetrahedron_p1_nedelec_basis {
public:
    using vector3 = std::array<double, 3>;
    using matrix3 = std::array<std::array<double, 3>, 3>;
    using basis_values = std::array<vector3, 6>;
    using basis_curls = std::array<vector3, 6>;
    using local_dof_indices = std::array<int, 6>;
    using local_orientation_signs = std::array<int, 6>;

    explicit tetrahedron_p1_nedelec_basis(const tetrahedron_mesh &mesh)
        : mesh_(mesh), topology_(mesh) {
        if (mesh_.cell().empty()) {
            throw std::invalid_argument("tetrahedron_p1_nedelec_basis: mesh has no cells.");
        }
    }

    [[nodiscard]] std::size_t number_of_dofs() const noexcept {
        return topology_.number_of_edges();
    }

    [[nodiscard]] static constexpr std::size_t number_of_local_dofs() noexcept { return 6; }

    [[nodiscard]] const tetrahedron_edge_topology &topology() const noexcept { return topology_; }

    [[nodiscard]] const tetrahedron_mesh &mesh() const noexcept { return mesh_; }

    [[nodiscard]] local_dof_indices cell_dofs(const std::size_t cell_id) const {
        checked_cell(cell_id);
        return topology_.cell_edges(cell_id);
    }

    [[nodiscard]] local_orientation_signs cell_orientation_signs(const std::size_t cell_id) const {
        checked_cell(cell_id);
        return topology_.cell_signs(cell_id);
    }

    [[nodiscard]] std::vector<std::size_t> boundary_dofs() const {
        return topology_.boundary_edges();
    }

    [[nodiscard]] static basis_values
    reference_basis(const double xi, const double eta, const double zeta) noexcept {
        const std::array<double, 4> lambda{{1.0 - xi - eta - zeta, xi, eta, zeta}};
        const std::array<vector3, 4> gradients{{vector3{{-1.0, -1.0, -1.0}},
                                                vector3{{1.0, 0.0, 0.0}}, vector3{{0.0, 1.0, 0.0}},
                                                vector3{{0.0, 0.0, 1.0}}}};
        const auto edges = tetrahedron_edge_topology::local_edge_vertices();
        basis_values result{};
        for (std::size_t edge = 0; edge < result.size(); ++edge) {
            const int i = edges[edge][0];
            const int j = edges[edge][1];
            result[edge] = subtract(
                scale(gradients[static_cast<std::size_t>(j)], lambda[static_cast<std::size_t>(i)]),
                scale(gradients[static_cast<std::size_t>(i)], lambda[static_cast<std::size_t>(j)]));
        }
        return result;
    }

    [[nodiscard]] static basis_curls reference_curls() noexcept {
        const std::array<vector3, 4> gradients{{vector3{{-1.0, -1.0, -1.0}},
                                                vector3{{1.0, 0.0, 0.0}}, vector3{{0.0, 1.0, 0.0}},
                                                vector3{{0.0, 0.0, 1.0}}}};
        const auto edges = tetrahedron_edge_topology::local_edge_vertices();
        basis_curls result{};
        for (std::size_t edge = 0; edge < result.size(); ++edge) {
            result[edge] = scale(cross(gradients[static_cast<std::size_t>(edges[edge][0])],
                                       gradients[static_cast<std::size_t>(edges[edge][1])]),
                                 2.0);
        }
        return result;
    }

    [[nodiscard]] matrix3 jacobian(const std::size_t cell_id) const {
        return geometry(cell_id).jacobian;
    }

    [[nodiscard]] matrix3 inverse_jacobian(const std::size_t cell_id) const {
        return geometry(cell_id).inverse;
    }

    [[nodiscard]] double jacobian_determinant(const std::size_t cell_id) const {
        return geometry(cell_id).determinant;
    }

    [[nodiscard]] Point3 reference_to_physical(const std::size_t cell_id,
                                               const double xi,
                                               const double eta,
                                               const double zeta) const {
        const geometry_data g = geometry(cell_id);
        const vector3 mapped =
            add(scale(column(g.jacobian, 0), xi),
                add(scale(column(g.jacobian, 1), eta), scale(column(g.jacobian, 2), zeta)));
        return {g.p0.x + mapped[0], g.p0.y + mapped[1], g.p0.z + mapped[2]};
    }

    [[nodiscard]] std::array<double, 3> physical_to_reference(const std::size_t cell_id,
                                                              const Point3 &point) const {
        const geometry_data g = geometry(cell_id);
        const vector3 delta{{point.x - g.p0.x, point.y - g.p0.y, point.z - g.p0.z}};
        return multiply(g.inverse, delta);
    }

    [[nodiscard]] basis_values evaluate(const std::size_t cell_id, const Point3 &point) const {
        const geometry_data g = geometry(cell_id);
        const auto reference = physical_to_reference(cell_id, point);
        const basis_values reference_values =
            reference_basis(reference[0], reference[1], reference[2]);
        const matrix3 inverse_transpose = transpose(g.inverse);
        const local_orientation_signs signs = cell_orientation_signs(cell_id);
        basis_values result{};
        for (std::size_t i = 0; i < result.size(); ++i) {
            result[i] = scale(multiply(inverse_transpose, reference_values[i]),
                              static_cast<double>(signs[i]));
        }
        return result;
    }

    [[nodiscard]] basis_curls curls(const std::size_t cell_id) const {
        const geometry_data g = geometry(cell_id);
        const basis_curls reference_values = reference_curls();
        const local_orientation_signs signs = cell_orientation_signs(cell_id);
        basis_curls result{};
        for (std::size_t i = 0; i < result.size(); ++i) {
            result[i] = scale(multiply(g.jacobian, reference_values[i]),
                              static_cast<double>(signs[i]) / g.determinant);
        }
        return result;
    }

    [[nodiscard]] vector3 interpolate(const std::size_t cell_id,
                                      const std::vector<double> &edge_dof_values,
                                      const Point3 &point) const {
        if (edge_dof_values.size() != number_of_dofs()) {
            throw std::invalid_argument(
                "tetrahedron_p1_nedelec_basis::interpolate: coefficient size mismatch.");
        }
        const local_dof_indices dofs = cell_dofs(cell_id);
        const basis_values values = evaluate(cell_id, point);
        vector3 result{{0.0, 0.0, 0.0}};
        for (std::size_t i = 0; i < values.size(); ++i) {
            result =
                add(result, scale(values[i], edge_dof_values[static_cast<std::size_t>(dofs[i])]));
        }
        return result;
    }

    [[nodiscard]] vector3 interpolate_curl(const std::size_t cell_id,
                                           const std::vector<double> &edge_dof_values) const {
        if (edge_dof_values.size() != number_of_dofs()) {
            throw std::invalid_argument(
                "tetrahedron_p1_nedelec_basis::interpolate_curl: coefficient size mismatch.");
        }
        const local_dof_indices dofs = cell_dofs(cell_id);
        const basis_curls values = curls(cell_id);
        vector3 result{{0.0, 0.0, 0.0}};
        for (std::size_t i = 0; i < values.size(); ++i) {
            result =
                add(result, scale(values[i], edge_dof_values[static_cast<std::size_t>(dofs[i])]));
        }
        return result;
    }

private:
    struct geometry_data {
        Point3 p0;
        matrix3 jacobian{};
        matrix3 inverse{};
        double determinant{0.0};
    };

    const tetrahedron_mesh &mesh_;
    tetrahedron_edge_topology topology_;

    void checked_cell(const std::size_t cell_id) const {
        if (cell_id >= mesh_.number_of_cells()) {
            throw std::out_of_range("tetrahedron_p1_nedelec_basis: cell index out of range.");
        }
    }

    [[nodiscard]] geometry_data geometry(const std::size_t cell_id) const {
        checked_cell(cell_id);
        const Tetrahedron &cell = mesh_.cell()[cell_id];
        const Point3 &p0 = mesh_.node()[static_cast<std::size_t>(cell.v[0])];
        const Point3 &p1 = mesh_.node()[static_cast<std::size_t>(cell.v[1])];
        const Point3 &p2 = mesh_.node()[static_cast<std::size_t>(cell.v[2])];
        const Point3 &p3 = mesh_.node()[static_cast<std::size_t>(cell.v[3])];
        matrix3 j{{{{p1.x - p0.x, p2.x - p0.x, p3.x - p0.x}},
                   {{p1.y - p0.y, p2.y - p0.y, p3.y - p0.y}},
                   {{p1.z - p0.z, p2.z - p0.z, p3.z - p0.z}}}};
        const double det = determinant(j);
        if (!(det > 0.0) || !std::isfinite(det)) {
            throw std::runtime_error("tetrahedron_p1_nedelec_basis: non-positive cell Jacobian.");
        }
        return {p0, j, inverse(j, det), det};
    }

    [[nodiscard]] static vector3 column(const matrix3 &a, const std::size_t c) {
        return {{a[0][c], a[1][c], a[2][c]}};
    }

    [[nodiscard]] static vector3 add(const vector3 &a, const vector3 &b) {
        return {{a[0] + b[0], a[1] + b[1], a[2] + b[2]}};
    }

    [[nodiscard]] static vector3 subtract(const vector3 &a, const vector3 &b) {
        return {{a[0] - b[0], a[1] - b[1], a[2] - b[2]}};
    }

    [[nodiscard]] static vector3 scale(const vector3 &a, const double factor) {
        return {{factor * a[0], factor * a[1], factor * a[2]}};
    }

    [[nodiscard]] static vector3 cross(const vector3 &a, const vector3 &b) {
        return {{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}};
    }

    [[nodiscard]] static double determinant(const matrix3 &a) {
        return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
               a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
               a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    }

    [[nodiscard]] static matrix3 transpose(const matrix3 &a) {
        return {{{{a[0][0], a[1][0], a[2][0]}},
                 {{a[0][1], a[1][1], a[2][1]}},
                 {{a[0][2], a[1][2], a[2][2]}}}};
    }

    [[nodiscard]] static vector3 multiply(const matrix3 &a, const vector3 &x) {
        return {{a[0][0] * x[0] + a[0][1] * x[1] + a[0][2] * x[2],
                 a[1][0] * x[0] + a[1][1] * x[1] + a[1][2] * x[2],
                 a[2][0] * x[0] + a[2][1] * x[1] + a[2][2] * x[2]}};
    }

    [[nodiscard]] static matrix3 inverse(const matrix3 &a, const double det) {
        matrix3 result{
            {{{a[1][1] * a[2][2] - a[1][2] * a[2][1], a[0][2] * a[2][1] - a[0][1] * a[2][2],
               a[0][1] * a[1][2] - a[0][2] * a[1][1]}},
             {{a[1][2] * a[2][0] - a[1][0] * a[2][2], a[0][0] * a[2][2] - a[0][2] * a[2][0],
               a[0][2] * a[1][0] - a[0][0] * a[1][2]}},
             {{a[1][0] * a[2][1] - a[1][1] * a[2][0], a[0][1] * a[2][0] - a[0][0] * a[2][1],
               a[0][0] * a[1][1] - a[0][1] * a[1][0]}}}};
        for (auto &row : result) {
            for (double &value : row) {
                value /= det;
            }
        }
        return result;
    }
};

} // namespace wfem
