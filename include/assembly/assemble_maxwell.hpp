#pragma once

#include "assembly/maxwell_system.hpp"
#include "space/edge_basis.hpp"
#include <array>
#include <map>
#include <stdexcept>

namespace wfem {

// Positive 4x4x4 Gauss-Duffy rule. The Duffy Jacobian raises the degree
// in the first integration variable by two, so all tetrahedral polynomials
// of total degree <= 5 are integrated exactly (up to roundoff).
inline const std::vector<tetrahedron_quadrature_point> &load_quadrature() {
    static const auto high = [] {
        constexpr double t[4] = {.0694318442029737124, .3300094782075718676, .6699905217924281324,
                                 .9305681557970262876};
        constexpr double w[4] = {.1739274225687269287, .3260725774312730713, .3260725774312730713,
                                 .1739274225687269287};
        std::vector<tetrahedron_quadrature_point> rule;
        rule.reserve(64);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                for (int k = 0; k < 4; ++k) {
                    const double a = 1 - t[i], b = 1 - t[j];
                    rule.push_back(
                        {{{t[i], a * t[j], a * b * t[k]}}, w[i] * w[j] * w[k] * a * a * b});
                }
        return rule;
    }();
    return high;
}

// Assemble the unconstrained operator a(u,v)=(curl u,curl v)-k^2(u,v).
// Both solves use the same free-edge matrix after boundary elimination.
template <class Forcing>
MaxwellAssembly assemble_maxwell(const tetrahedron_mesh &mesh,
                                 const edge_basis &basis,
                                 const Forcing &forcing,
                                 double wave_number = 1.0) {
    if (&mesh != &basis.mesh())
        throw std::invalid_argument("assemble_maxwell: mesh and basis do not match");
    if (!std::isfinite(wave_number) || wave_number <= 0)
        throw std::invalid_argument("assemble_maxwell: require finite k > 0");
    const double k_squared = wave_number * wave_number;
    using V = edge_basis::V;
    struct LocalData {
        std::array<std::array<double, 12>, 12> matrix{};
        std::array<std::array<V, 12>, 64> values{};
    };
    const auto dot = [](const V &a, const V &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    const int nd = basis.local_size();
    const auto &rule = tetrahedron_degree4_rule();
    const auto &load_rule = load_quadrature();
    MaxwellAssembly out(basis.number_of_dofs());
    out.matrix.reserve(mesh.number_of_cells() * static_cast<std::size_t>(nd * nd));

    // Equal affine Jacobians and edge signs have identical local matrices and
    // physical basis values at reference quadrature points. The Kuhn mesh
    // repeats just six tetrahedron shapes.
    using Key = std::array<double, 15>;
    std::map<Key, LocalData> cache;
    constexpr std::size_t cache_limit = 128;
    for (std::size_t k = 0; k < mesh.number_of_cells(); ++k) {
        const auto geometry = basis.geometry(k);
        Key key{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                key[3 * i + j] = geometry.jacobian[i][j];
        const auto &signs = basis.topology().cell_signs(k);
        for (int i = 0; i < 6; ++i)
            key[9 + i] = signs[i];
        const auto found = cache.find(key);
        LocalData temporary;
        const LocalData *local = nullptr;
        if (found != cache.end())
            local = &found->second;
        else {
            const auto curls = basis.curls(k, geometry);
            for (std::size_t q = 0; q < rule.size(); ++q) {
                const auto &x = rule[q].reference;
                const std::array<double, 4> lambda{{1 - x[0] - x[1] - x[2], x[0], x[1], x[2]}};
                const auto values = basis.evaluate_barycentric(k, lambda, geometry);
                const double weight = geometry.determinant * rule[q].weight;
                for (int i = 0; i < nd; ++i) {
                    for (int j = 0; j < nd; ++j)
                        temporary.matrix[i][j] += weight * (dot(curls[i], curls[j]) -
                                                            k_squared * dot(values[i], values[j]));
                }
            }
            for (std::size_t q = 0; q < load_rule.size(); ++q) {
                const auto &x = load_rule[q].reference;
                const auto values = basis.evaluate_barycentric(
                    k, {{1 - x[0] - x[1] - x[2], x[0], x[1], x[2]}}, geometry);
                for (int i = 0; i < nd; ++i)
                    temporary.values[q][i] = values[i];
            }
            local = cache.size() < cache_limit ? &cache.emplace(key, temporary).first->second
                                               : &temporary;
        }
        std::array<double, 12> rhs{};
        for (std::size_t q = 0; q < load_rule.size(); ++q) {
            const auto p = edge_basis::map_reference(geometry, load_rule[q].reference);
            const auto f = forcing(p.x, p.y, p.z);
            const double weight = geometry.determinant * load_rule[q].weight;
            for (int i = 0; i < nd; ++i)
                rhs[i] += weight * dot(f, local->values[q][i]);
        }
        const auto dofs = basis.cell_dofs(k);
        for (int i = 0; i < nd; ++i) {
            out.rhs[dofs[i]] += rhs[i];
            for (int j = 0; j < nd; ++j)
                out.matrix.add(dofs[i], dofs[j], local->matrix[i][j]);
        }
    }
    out.matrix.compress();
    return out;
}

} // namespace wfem
