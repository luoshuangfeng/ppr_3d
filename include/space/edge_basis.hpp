#pragma once

#include "space/tetrahedron_p1_nedelec_basis.hpp"
#include "space/tetrahedron_nedelec_second_linear_basis.hpp"
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace wfem {

// Common interface for the lowest first family and degree-one second family.
// Second-family global DOFs are interleaved:
//   2e   = integral_0^1 v(a+t(b-a)).(b-a) dt,
//   2e+1 = integral_0^1 (2t-1) v(a+t(b-a)).(b-a) dt.
// Reversing an edge negates its zeroth moment and preserves its first moment.
class edge_basis {
public:
    using V = std::array<double, 3>;
    using matrix3 = std::array<V, 3>;
    struct cell_geometry {
        Point3 origin;
        matrix3 jacobian{};
        std::array<V, 4> gradients{};
        double determinant = 0;
    };

    explicit edge_basis(const tetrahedron_mesh &mesh, int family)
        : first_(mesh),
          second_(family == 2 ? std::make_unique<tetrahedron_nedelec_second_linear_basis>(mesh)
                              : nullptr),
          family_(family) {
        if (family != 1 && family != 2)
            throw std::invalid_argument("edge_basis: family must be 1 or 2");
    }

    const tetrahedron_p1_nedelec_basis &first_basis() const noexcept { return first_; }
    const tetrahedron_nedelec_second_linear_basis &second_basis() const {
        if (!second_) throw std::logic_error("second_basis requested for first family");
        return *second_;
    }
    const tetrahedron_mesh &mesh() const noexcept { return first_.mesh(); }
    const tetrahedron_edge_topology &topology() const noexcept { return first_.topology(); }
    int family() const noexcept { return family_; }
    int local_size() const noexcept { return 6 * family_; }
    std::size_t number_of_dofs() const noexcept {
        return second_ ? second_->number_of_dofs() : first_.number_of_dofs();
    }
    std::size_t edge_dof(std::size_t edge, int moment = 0) const {
        if (moment < 0 || moment >= family_ || edge >= topology().number_of_edges())
            throw std::out_of_range("edge_basis: invalid edge or moment");
        return family_ * edge + moment;
    }

    std::vector<int> cell_dofs(std::size_t k) const {
        if (second_) {
            const auto out = second_->cell_dofs(k);
            return {out.begin(), out.end()};
        }
        const auto &edges = topology().cell_edges(k);
        std::vector<int> out(local_size());
        for (int e = 0; e < 6; ++e)
            for (int q = 0; q < family_; ++q)
                out[family_ * e + q] = family_ * edges[e] + q;
        return out;
    }

    std::vector<std::size_t> boundary_dofs() const {
        if (second_) return second_->boundary_dofs();
        const auto edges = topology().boundary_edges();
        std::vector<std::size_t> out;
        out.reserve(family_ * edges.size());
        for (auto e : edges)
            for (int q = 0; q < family_; ++q)
                out.push_back(family_ * e + q);
        return out;
    }

    cell_geometry geometry(std::size_t k) const {
        const auto &cell = mesh().cell().at(k);
        cell_geometry g;
        g.origin = mesh().node()[cell.v[0]];
        std::array<V, 3> columns{};
        for (int j = 0; j < 3; ++j) {
            const auto &p = mesh().node()[cell.v[j + 1]];
            columns[j] = {{p.x - g.origin.x, p.y - g.origin.y, p.z - g.origin.z}};
            for (int i = 0; i < 3; ++i)
                g.jacobian[i][j] = columns[j][i];
        }
        g.determinant = dot(columns[0], cross(columns[1], columns[2]));
        if (!(g.determinant > 0) || !std::isfinite(g.determinant))
            throw std::runtime_error("edge_basis: nonpositive cell Jacobian");
        for (int j = 0; j < 3; ++j) {
            g.gradients[j + 1] = cross(columns[(j + 1) % 3], columns[(j + 2) % 3]);
            for (int i = 0; i < 3; ++i) {
                g.gradients[j + 1][i] /= g.determinant;
                g.gradients[0][i] -= g.gradients[j + 1][i];
            }
        }
        return g;
    }

    double jacobian_determinant(std::size_t k) const { return geometry(k).determinant; }

    static Point3 map_reference(const cell_geometry &g, const V &xi) {
        V p{{g.origin.x, g.origin.y, g.origin.z}};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                p[i] += g.jacobian[i][j] * xi[j];
        return {p[0], p[1], p[2]};
    }

    Point3 reference_to_physical(std::size_t k, double xi, double eta, double zeta) const {
        return map_reference(geometry(k), {{xi, eta, zeta}});
    }

    // Geometry and barycentric coordinates can be reused during quadrature.
    std::vector<V> evaluate_barycentric(std::size_t k,
                                        const std::array<double, 4> &lambda,
                                        const cell_geometry &g) const {
        if (second_) {
            const auto out = second_->evaluate_reference(k, lambda[1], lambda[2], lambda[3]);
            return {out.begin(), out.end()};
        }
        const auto edges = tetrahedron_edge_topology::local_edge_vertices();
        const auto &signs = topology().cell_signs(k);
        std::vector<V> out(local_size());
        for (int e = 0; e < 6; ++e) {
            const int i = edges[e][0], j = edges[e][1];
            for (int c = 0; c < 3; ++c) {
                out[family_ * e][c] =
                    signs[e] * (lambda[i] * g.gradients[j][c] - lambda[j] * g.gradients[i][c]);
            }
        }
        return out;
    }

    std::vector<V> evaluate(std::size_t k, const Point3 &p) const {
        if (second_) {
            const auto out = second_->evaluate(k, p);
            return {out.begin(), out.end()};
        }
        const auto g = geometry(k);
        const V delta{{p.x - g.origin.x, p.y - g.origin.y, p.z - g.origin.z}};
        std::array<double, 4> lambda{{1, 0, 0, 0}};
        for (int j = 1; j < 4; ++j) {
            lambda[j] = dot(g.gradients[j], delta);
            lambda[0] -= lambda[j];
        }
        return evaluate_barycentric(k, lambda, g);
    }

    std::vector<V> curls(std::size_t k, const cell_geometry &g) const {
        if (second_) {
            const auto out = second_->curls(k);
            return {out.begin(), out.end()};
        }
        const auto edges = tetrahedron_edge_topology::local_edge_vertices();
        const auto &signs = topology().cell_signs(k);
        std::vector<V> out(local_size());
        for (int e = 0; e < 6; ++e) {
            const auto v = cross(g.gradients[edges[e][0]], g.gradients[edges[e][1]]);
            for (int c = 0; c < 3; ++c)
                out[family_ * e][c] = 2 * signs[e] * v[c];
        }
        return out; // Odd second-family basis functions are gradients.
    }

    std::vector<V> curls(std::size_t k) const { return curls(k, geometry(k)); }

    V interpolate(std::size_t k, const std::vector<double> &solution, const Point3 &p) const {
        if (second_) return second_->interpolate(k, solution, p);
        check_solution(solution);
        const auto dofs = cell_dofs(k);
        const auto values = evaluate(k, p);
        V out{};
        for (int i = 0; i < local_size(); ++i)
            for (int c = 0; c < 3; ++c)
                out[c] += values[i][c] * solution[dofs[i]];
        return out;
    }

    V interpolate_curl(std::size_t k, const std::vector<double> &solution) const {
        if (second_) return second_->interpolate_curl(k, solution);
        check_solution(solution);
        const auto dofs = cell_dofs(k);
        const auto values = curls(k);
        V out{};
        for (int i = 0; i < local_size(); ++i)
            for (int c = 0; c < 3; ++c)
                out[c] += values[i][c] * solution[dofs[i]];
        return out;
    }

private:
    tetrahedron_p1_nedelec_basis first_;
    std::unique_ptr<tetrahedron_nedelec_second_linear_basis> second_;
    int family_;
    static double dot(const V &a, const V &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
    static V cross(const V &a, const V &b) {
        return {{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}};
    }
    void check_solution(const std::vector<double> &solution) const {
        if (solution.size() != number_of_dofs())
            throw std::invalid_argument("edge_basis: solution size mismatch");
    }
};

} // namespace wfem
