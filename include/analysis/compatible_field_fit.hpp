#pragma once
#include "analysis/ppr_qr.hpp"
#include <memory>
#include <utility>
#include <stdexcept>

namespace wfem {
// Field recovery with a discrete-gradient correction on the patch graph.
// P2^3 = C(11 curl-carrying polynomials) + grad(P3)(19 polynomials).
// H is the weighted vertex-edge incidence matrix (one vertex fixed).
// P = I-H(H^T H)^(-1)H^T. Fit [P C, G] to edge-average data, then
// subtract G^+ C*c from the gradient coefficients. The returned object is
// still a complete P2 vector field, in the ordinary monomial basis.
// This realizes min ||C*c + G*g + H*psi - u|| subject to G^T H*psi=0.
// Thus every discrete gradient has zero recovered curl.
class compatible_field_fit {
public:
    using Row = ppr_qr<30>::row;
    using V = std::array<double, 3>;
    int rank = 0;
    double sigma_lower = 0, condition_upper = 0;
    compatible_field_fit() = default;
    compatible_field_fit(const std::vector<Row> &a,
                         const std::vector<std::pair<int, int>> &endpoints,
                         const std::vector<double> &edge_scale,
                         int node_count) {
        const auto &t = transformation();
        const int m = static_cast<int>(a.size()), nv = node_count - 1;
        std::vector<Row> design(m);
        std::vector<ppr_qr<19>::row> gradients(m);
        std::vector<double> curl_data(m * 11), lap(nv * nv), rhs(nv * 11);
        for (int r = 0; r < m; ++r) {
            for (int j = 0; j < 30; ++j)
                for (int k = 0; k < 30; ++k)
                    if (t[j][k] != 0) design[r][j] += a[r][k] * t[j][k];
            for (int j = 0; j < 19; ++j)
                gradients[r][j] = design[r][11 + j];
            for (int j = 0; j < 11; ++j)
                curl_data[r * 11 + j] = design[r][j];
            const int va = endpoints[r].first - 1, vb = endpoints[r].second - 1;
            const double w = edge_scale[r], w2 = w * w;
            if (va >= 0) {
                lap[va * nv + va] += w2;
                for (int j = 0; j < 11; ++j)
                    rhs[va * 11 + j] -= w * design[r][j];
            }
            if (vb >= 0) {
                lap[vb * nv + vb] += w2;
                for (int j = 0; j < 11; ++j)
                    rhs[vb * 11 + j] += w * design[r][j];
            }
            if (va >= 0 && vb >= 0) {
                lap[va * nv + vb] -= w2;
                lap[vb * nv + va] -= w2;
            }
        }
        // The graph Laplacian has only the constant nullspace; fixing one
        // vertex makes it SPD. This is a small, bounded-size patch solve.
        for (int i = 0; i < nv; ++i)
            for (int j = 0; j <= i; ++j) {
                double v = lap[i * nv + j];
                for (int k = 0; k < j; ++k)
                    v -= lap[i * nv + k] * lap[j * nv + k];
                if (i == j) {
                    if (!(v > 1e-13)) throw std::runtime_error("disconnected/singular patch graph");
                    lap[i * nv + j] = std::sqrt(v);
                } else
                    lap[i * nv + j] = v / lap[j * nv + j];
            }
        for (int s = 0; s < 11; ++s) {
            for (int i = 0; i < nv; ++i) {
                double v = rhs[i * 11 + s];
                for (int j = 0; j < i; ++j)
                    v -= lap[i * nv + j] * rhs[j * 11 + s];
                rhs[i * 11 + s] = v / lap[i * nv + i];
            }
            for (int i = nv - 1; i >= 0; --i) {
                double v = rhs[i * 11 + s];
                for (int j = i + 1; j < nv; ++j)
                    v -= lap[j * nv + i] * rhs[j * 11 + s];
                rhs[i * 11 + s] = v / lap[i * nv + i];
            }
        }
        for (int r = 0; r < m; ++r) {
            const int va = endpoints[r].first - 1, vb = endpoints[r].second - 1;
            const double w = edge_scale[r];
            for (int j = 0; j < 11; ++j)
                design[r][j] -=
                    w * ((vb >= 0 ? rhs[vb * 11 + j] : 0) - (va >= 0 ? rhs[va * 11 + j] : 0));
        }
        const ppr_qr<19> gqr(std::move(gradients));
        if (gqr.rank != 19) throw std::runtime_error("polynomial gradient fit rank deficient");
        correction_ = gqr.solve(std::move(curl_data), 11);
        qr_ = ppr_qr<30>(std::move(design));
        rank = qr_.rank;
        // Diagnostics refer to the projected [PC,G] matrix, not v1's A.
        sigma_lower = qr_.sigma_lower;
        condition_upper = qr_.condition_upper;
    }
    std::vector<Row> solve(std::vector<double> b, int nrhs) const {
        const auto coefficients = qr_.solve(std::move(b), nrhs);
        std::vector<Row> out(nrhs);
        const auto &t = transformation();
        for (int s = 0; s < nrhs; ++s) {
            Row c = coefficients[s];
            for (int j = 0; j < 19; ++j)
                for (int k = 0; k < 11; ++k)
                    c[11 + j] -= correction_[k][j] * c[k];
            for (int j = 0; j < 30; ++j)
                for (int k = 0; k < 30; ++k)
                    out[s][k] += t[j][k] * c[j];
        }
        return out;
    }
    static const std::array<Row, 30> &field_basis_transformation() { return transformation(); }

private:
    ppr_qr<30> qr_;
    std::vector<ppr_qr<19>::row> correction_;
    static V cross(V a, V b) {
        return {{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}};
    }
    static V curl_primitive(int j, V x) {
        // curl_xi [a cross xi/2 + (B xi) cross xi/3] = a+B xi,
        // provided trace(B)=0. This defines a field basis, not a flux fit.
        V a{}, b{};
        if (j < 3) a[j] = 1;
        if (j == 3) b = {{x[0], 0, -x[2]}};
        if (j == 4) b[0] = x[1];
        if (j == 5) b[0] = x[2];
        if (j == 6) b[1] = x[0];
        if (j == 7) b = {{0, x[1], -x[2]}};
        if (j == 8) b[1] = x[2];
        if (j == 9) b[2] = x[0];
        if (j == 10) b[2] = x[1];
        const auto u = cross(a, x), v = cross(b, x);
        V out{};
        for (int k = 0; k < 3; ++k)
            out[k] = u[k] / 2 + v[k] / 3;
        return out;
    }
    static const std::array<Row, 30> &transformation() {
        static const std::array<Row, 30> t = [] {
            std::array<Row, 30> out{};
            for (int j = 0; j < 11; ++j) {
                for (int axis = 0; axis < 3; ++axis) {
                    V x{}, y{};
                    x[axis] = 1;
                    y[axis] = -1;
                    const auto p = curl_primitive(j, x), m = curl_primitive(j, y);
                    for (int c = 0; c < 3; ++c) {
                        out[j][c * 10 + 1 + axis] = (p[c] - m[c]) / 2;
                        out[j][c * 10 + 4 + axis] = (p[c] + m[c]) / 2;
                    }
                }
                int mon = 7;
                for (int i = 0; i < 3; ++i)
                    for (int k = i + 1; k < 3; ++k) {
                        V x{}, y{}, z{};
                        x[i] = 1;
                        y[k] = 1;
                        z[i] = z[k] = 1;
                        const auto a = curl_primitive(j, x), b = curl_primitive(j, y),
                                   c = curl_primitive(j, z);
                        for (int comp = 0; comp < 3; ++comp)
                            out[j][comp * 10 + mon] = c[comp] - a[comp] - b[comp];
                        ++mon;
                    }
            }
            const std::array<std::array<int, 3>, 10> p2{{{{0, 0, 0}},
                                                         {{1, 0, 0}},
                                                         {{0, 1, 0}},
                                                         {{0, 0, 1}},
                                                         {{2, 0, 0}},
                                                         {{0, 2, 0}},
                                                         {{0, 0, 2}},
                                                         {{1, 1, 0}},
                                                         {{1, 0, 1}},
                                                         {{0, 1, 1}}}};
            int col = 11;
            for (int degree = 1; degree <= 3; ++degree)
                for (int a = 0; a <= degree; ++a)
                    for (int b = 0; b <= degree - a; ++b) {
                        std::array<int, 3> power{{a, b, degree - a - b}};
                        for (int comp = 0; comp < 3; ++comp)
                            if (power[comp]) {
                                auto d = power;
                                const int factor = d[comp]--;
                                int mon = 0;
                                while (mon < 10 && p2[mon] != d)
                                    ++mon;
                                out[col][comp * 10 + mon] = factor;
                            }
                        ++col;
                    }
            return out;
        }();
        return t;
    }
};

} // namespace wfem
