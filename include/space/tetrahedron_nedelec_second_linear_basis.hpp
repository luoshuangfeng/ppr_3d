#pragma once

#include "space/tetrahedron_p1_nedelec_basis.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace wfem {

// Lowest-order (degree-one) Nedelec second-family element on tetrahedra.
// Its local space is [P1]^3 and it has two oriented tangential moments per
// edge: integral u.dx and integral (2t-1) u.dx, t in [0,1].
class tetrahedron_nedelec_second_linear_basis {
public:
    using V = std::array<double, 3>;
    using M3 = std::array<std::array<double, 3>, 3>;
    using values_type = std::array<V, 12>;
    using dofs_type = std::array<int, 12>;
    using signs_type = std::array<int, 12>;

    explicit tetrahedron_nedelec_second_linear_basis(const tetrahedron_mesh &mesh)
        : geometry_(mesh), topology_(mesh) {}

    [[nodiscard]] std::size_t number_of_dofs() const noexcept {
        return 2 * topology_.number_of_edges();
    }
    [[nodiscard]] static constexpr std::size_t number_of_local_dofs() noexcept { return 12; }
    [[nodiscard]] const tetrahedron_mesh &mesh() const noexcept { return geometry_.mesh(); }
    [[nodiscard]] const tetrahedron_edge_topology &topology() const noexcept { return topology_; }
    [[nodiscard]] double jacobian_determinant(std::size_t k) const {
        return geometry_.jacobian_determinant(k);
    }
    [[nodiscard]] Point3 reference_to_physical(std::size_t k, double x, double y, double z) const {
        return geometry_.reference_to_physical(k, x, y, z);
    }

    [[nodiscard]] dofs_type cell_dofs(std::size_t k) const {
        const auto edges = topology_.cell_edges(k);
        dofs_type out{};
        for (std::size_t e = 0; e < 6; ++e) {
            out[2 * e] = 2 * edges[e];
            out[2 * e + 1] = 2 * edges[e] + 1;
        }
        return out;
    }
    [[nodiscard]] signs_type cell_orientation_signs(std::size_t k) const {
        const auto s = topology_.cell_signs(k);
        signs_type out{};
        for (std::size_t e = 0; e < 6; ++e) {
            out[2 * e] = s[e];
            out[2 * e + 1] = 1;
        }
        return out;
    }
    [[nodiscard]] std::vector<std::size_t> boundary_dofs() const {
        std::vector<std::size_t> out;
        for (auto e : topology_.boundary_edges()) {
            out.push_back(2 * e);
            out.push_back(2 * e + 1);
        }
        return out;
    }

    [[nodiscard]] static values_type reference_basis(double x, double y, double z) {
        const std::array<double, 4> m{{1, x, y, z}};
        values_type out{};
        const auto &c = coefficients();
        for (std::size_t j = 0; j < 12; ++j)
            for (int comp = 0; comp < 3; ++comp)
                for (int q = 0; q < 4; ++q)
                    out[j][comp] += c[j][4 * comp + q] * m[q];
        return out;
    }
    [[nodiscard]] static values_type reference_curls() {
        values_type out{};
        const auto &c = coefficients();
        for (std::size_t j = 0; j < 12; ++j) {
            const V dx{{c[j][1], c[j][5], c[j][9]}};
            const V dy{{c[j][2], c[j][6], c[j][10]}};
            const V dz{{c[j][3], c[j][7], c[j][11]}};
            out[j] = {{dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]}};
        }
        return out;
    }

    [[nodiscard]] values_type evaluate(std::size_t k, const Point3 &p) const {
        const auto r = geometry_.physical_to_reference(k, p);
        return evaluate_reference(k, r[0], r[1], r[2]);
    }
    [[nodiscard]] values_type
    evaluate_reference(std::size_t k, double x, double y, double z) const {
        const auto ref = reference_basis(x, y, z);
        const M3 invt = transpose(geometry_.inverse_jacobian(k));
        const auto signs = cell_orientation_signs(k);
        values_type out{};
        for (std::size_t j = 0; j < 12; ++j)
            out[j] = scale(multiply(invt, ref[j]), static_cast<double>(signs[j]));
        return out;
    }
    [[nodiscard]] values_type curls(std::size_t k) const {
        const auto ref = reference_curls();
        const auto jmat = geometry_.jacobian(k);
        const auto signs = cell_orientation_signs(k);
        const double det = geometry_.jacobian_determinant(k);
        values_type out{};
        for (std::size_t j = 0; j < 12; ++j)
            out[j] = scale(multiply(jmat, ref[j]), static_cast<double>(signs[j]) / det);
        return out;
    }
    [[nodiscard]] V
    interpolate(std::size_t k, const std::vector<double> &dofs, const Point3 &p) const {
        if (dofs.size() != number_of_dofs())
            throw std::invalid_argument("Nedelec2 interpolate: dof size mismatch");
        const auto ids = cell_dofs(k);
        const auto v = evaluate(k, p);
        V out{};
        for (std::size_t j = 0; j < 12; ++j)
            for (int c = 0; c < 3; ++c)
                out[c] += dofs[ids[j]] * v[j][c];
        return out;
    }
    [[nodiscard]] V interpolate_curl(std::size_t k, const std::vector<double> &dofs) const {
        if (dofs.size() != number_of_dofs())
            throw std::invalid_argument("Nedelec2 curl: dof size mismatch");
        const auto ids = cell_dofs(k);
        const auto v = curls(k);
        V out{};
        for (std::size_t j = 0; j < 12; ++j)
            for (int c = 0; c < 3; ++c)
                out[c] += dofs[ids[j]] * v[j][c];
        return out;
    }

private:
    using Coeff = std::array<double, 12>;
    tetrahedron_p1_nedelec_basis geometry_;
    tetrahedron_edge_topology topology_;

    static V scale(V a, double s) {
        for (double &x : a)
            x *= s;
        return a;
    }
    static V multiply(const M3 &a, const V &x) {
        V y{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                y[i] += a[i][j] * x[j];
        return y;
    }
    static M3 transpose(const M3 &a) {
        M3 b{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                b[i][j] = a[j][i];
        return b;
    }

    [[nodiscard]] static const std::array<Coeff, 12> &coefficients() {
        static const auto result = [] {
            // D maps the 12 monomial vector fields (component times 1,x,y,z)
            // to the 12 edge moments. Basis coefficients are D^{-1}.
            std::array<std::array<double, 24>, 12> a{};
            constexpr double v[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
            const auto edges = tetrahedron_edge_topology::local_edge_vertices();
            for (int e = 0; e < 6; ++e) {
                const int i = edges[e][0], j = edges[e][1];
                const double mi[4] = {1, v[i][0], v[i][1], v[i][2]};
                const double mj[4] = {1, v[j][0], v[j][1], v[j][2]};
                for (int c = 0; c < 3; ++c)
                    for (int m = 0; m < 4; ++m) {
                        const int col = 4 * c + m;
                        a[2 * e][col] = (v[j][c] - v[i][c]) * (mi[m] + mj[m]) / 2.;
                        a[2 * e + 1][col] = (v[j][c] - v[i][c]) * (mj[m] - mi[m]) / 6.;
                    }
            }
            for (int i = 0; i < 12; ++i)
                a[i][12 + i] = 1.;
            for (int k = 0; k < 12; ++k) {
                int pivot = k;
                for (int i = k + 1; i < 12; ++i)
                    if (std::abs(a[i][k]) > std::abs(a[pivot][k])) pivot = i;
                if (std::abs(a[pivot][k]) < 1e-14)
                    throw std::runtime_error("singular Nedelec2 reference moment matrix");
                std::swap(a[k], a[pivot]);
                const double d = a[k][k];
                for (int j = 0; j < 24; ++j)
                    a[k][j] /= d;
                for (int i = 0; i < 12; ++i)
                    if (i != k) {
                        const double f = a[i][k];
                        for (int j = 0; j < 24; ++j)
                            a[i][j] -= f * a[k][j];
                    }
            }
            std::array<Coeff, 12> c{};
            for (int basis = 0; basis < 12; ++basis)
                for (int mon = 0; mon < 12; ++mon)
                    c[basis][mon] = a[mon][12 + basis];
            return c;
        }();
        return result;
    }
};

} // namespace wfem
