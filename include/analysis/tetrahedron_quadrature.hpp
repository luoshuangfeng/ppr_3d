#pragma once

#include <array>
#include <cstddef>

namespace wfem {

struct tetrahedron_quadrature_point {
    std::array<double, 3> reference{{0.0, 0.0, 0.0}};
    double weight{0.0};
};

/**
 * @brief Symmetric degree-four rule on the unit reference tetrahedron.
 *
 * The weights include the reference tetrahedron volume (1/6), so the rule
 * can be used directly with the positive Jacobian determinant.
 */
[[nodiscard]] inline const std::array<tetrahedron_quadrature_point, 11> &
tetrahedron_degree4_rule() noexcept {
    constexpr double a = 0.785714285714285714285714285714;
    constexpr double b = 0.0714285714285714285714285714286;
    constexpr double c = 0.399403576166799219;
    constexpr double d = 0.100596423833200781;
    constexpr double w0 = -0.0131555555555555555555555555556;
    constexpr double w1 = 0.00762222222222222222222222222222;
    constexpr double w2 = 0.0248888888888888888888888888889;
    static constexpr std::array<tetrahedron_quadrature_point, 11> rule{{{{{0.25, 0.25, 0.25}}, w0},
                                                                        {{{b, b, b}}, w1},
                                                                        {{{a, b, b}}, w1},
                                                                        {{{b, a, b}}, w1},
                                                                        {{{b, b, a}}, w1},
                                                                        {{{c, c, d}}, w2},
                                                                        {{{c, d, c}}, w2},
                                                                        {{{d, c, c}}, w2},
                                                                        {{{c, d, d}}, w2},
                                                                        {{{d, c, d}}, w2},
                                                                        {{{d, d, c}}, w2}}};
    return rule;
}

} // namespace wfem
