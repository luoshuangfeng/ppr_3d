#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace wfem {
// Column-pivoted Householder QR. Factor once per reference patch and reuse
// the factors for each new vector of edge data.
template <int N> struct ppr_qr {
    using row = std::array<double, N>;
    std::vector<row> a;
    std::array<int, N> perm{};
    std::array<double, N> tau{};
    int rank = 0;
    double sigma_lower = 0, condition_upper = std::numeric_limits<double>::infinity();
    ppr_qr() = default;
    explicit ppr_qr(std::vector<row> matrix) : a(std::move(matrix)) {
        const int m = static_cast<int>(a.size());
        double frob2 = 0;
        for (const auto &r : a)
            for (double v : r)
                frob2 += v * v;
        for (int j = 0; j < N; ++j)
            perm[j] = j;
        const double tol =
            128 * std::numeric_limits<double>::epsilon() * std::max(m, N) * std::sqrt(frob2);
        for (int k = 0; k < N && k < m; ++k) {
            int pivot = k;
            double best = -1;
            for (int j = k; j < N; ++j) {
                double s = 0;
                for (int i = k; i < m; ++i)
                    s += a[i][j] * a[i][j];
                if (s > best) {
                    best = s;
                    pivot = j;
                }
            }
            if (std::sqrt(best) <= tol) break;
            for (auto &r : a)
                std::swap(r[k], r[pivot]);
            std::swap(perm[k], perm[pivot]);
            const double old = a[k][k], beta = -std::copysign(std::sqrt(best), old);
            tau[k] = (beta - old) / beta;
            for (int i = k + 1; i < m; ++i)
                a[i][k] /= (old - beta);
            a[k][k] = beta;
            for (int j = k + 1; j < N; ++j) {
                double v = a[k][j];
                for (int i = k + 1; i < m; ++i)
                    v += a[i][k] * a[i][j];
                v *= tau[k];
                a[k][j] -= v;
                for (int i = k + 1; i < m; ++i)
                    a[i][j] -= a[i][k] * v;
            }
            ++rank;
        }
        if (rank != N) return;
        double inv2 = 0;
        for (int col = 0; col < N; ++col) {
            row x{};
            for (int i = N - 1; i >= 0; --i) {
                double v = i == col ? 1 : 0;
                for (int j = i + 1; j < N; ++j)
                    v -= a[i][j] * x[j];
                x[i] = v / a[i][i];
                inv2 += x[i] * x[i];
            }
        }
        // Bounds for A/sqrt(m), NOT exact singular values/condition numbers.
        sigma_lower = 1 / std::sqrt(m * inv2);
        condition_upper = std::sqrt(frob2 * inv2);
    }
    std::vector<row> solve(std::vector<double> b, int nrhs) const {
        std::vector<row> out(nrhs);
        if (rank != N) return out;
        const int m = static_cast<int>(a.size());
        for (int k = 0; k < N; ++k)
            for (int s = 0; s < nrhs; ++s) {
                double v = b[k * nrhs + s];
                for (int i = k + 1; i < m; ++i)
                    v += a[i][k] * b[i * nrhs + s];
                v *= tau[k];
                b[k * nrhs + s] -= v;
                for (int i = k + 1; i < m; ++i)
                    b[i * nrhs + s] -= a[i][k] * v;
            }
        for (int s = 0; s < nrhs; ++s) {
            row x{};
            for (int i = N - 1; i >= 0; --i) {
                double v = b[i * nrhs + s];
                for (int j = i + 1; j < N; ++j)
                    v -= a[i][j] * x[j];
                x[i] = v / a[i][i];
            }
            for (int i = 0; i < N; ++i)
                out[s][perm[i]] = x[i];
        }
        return out;
    }
};
} // namespace wfem
