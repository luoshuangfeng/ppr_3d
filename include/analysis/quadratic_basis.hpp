#pragma once
#include "analysis/ppr_qr.hpp"
#include "analysis/compatible_field_fit.hpp"
#include "space/tetrahedron_p1_nedelec_basis.hpp"
#include <map>
#include <memory>
#include <stdexcept>

namespace wfem {
namespace ppr_detail {
using V = std::array<double, 3>;
using I = std::array<int, 3>;
inline V sub(Point3 a, Point3 b) {
    return {{a.x - b.x, a.y - b.y, a.z - b.z}};
}
inline double dot(V a, V b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline V scaled(Point3 p, Point3 c, double h) {
    V v = sub(p, c);
    for (auto &x : v)
        x /= h;
    return v;
}
inline I logical(int id, int n) {
    const int m = n + 1;
    return {{id % m, (id / m) % m, id / (m * m)}};
}
inline int node_id(I p, int n) {
    const int m = n + 1;
    return p[0] + m * (p[1] + m * p[2]);
}
inline std::array<double, 10> poly(V v) {
    const auto x = v[0], y = v[1], z = v[2];
    return {{1, x, y, z, x * x, y * y, z * z, x * y, x * z, y * z}};
}
inline std::array<V, 10> grad(V v) {
    const auto x = v[0], y = v[1], z = v[2];
    return {{{{0, 0, 0}},
             {{1, 0, 0}},
             {{0, 1, 0}},
             {{0, 0, 1}},
             {{2 * x, 0, 0}},
             {{0, 2 * y, 0}},
             {{0, 0, 2 * z}},
             {{y, x, 0}},
             {{z, 0, x}},
             {{0, z, y}}}};
}

// Integral of each P2 vector basis along a physical edge, divided by length.
// Simpson is exact for these degree-two polynomials; data use the SAME functional.
inline ppr_qr<30>::row field_row(Point3 a, Point3 b, Point3 center, double h) {
    V d = sub(b, a);
    const double len = std::sqrt(dot(d, d));
    const Point3 m{(a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2};
    const auto pa = poly(scaled(a, center, h)), pb = poly(scaled(b, center, h)),
               pm = poly(scaled(m, center, h));
    ppr_qr<30>::row row{};
    for (int c = 0; c < 3; ++c)
        for (int j = 0; j < 10; ++j)
            row[10 * c + j] = d[c] / len * (pa[j] + 4 * pm[j] + pb[j]) / 6;
    return row;
}
inline V field_curl(const ppr_qr<30>::row &a, V x, double h) {
    const auto g = grad(x);
    V v{};
    for (int j = 0; j < 10; ++j) {
        v[0] += (a[20 + j] * g[j][1] - a[10 + j] * g[j][2]) / h;
        v[1] += (a[j] * g[j][2] - a[20 + j] * g[j][0]) / h;
        v[2] += (a[10 + j] * g[j][0] - a[j] * g[j][1]) / h;
    }
    return v;
}

} // namespace ppr_detail
} // namespace wfem
