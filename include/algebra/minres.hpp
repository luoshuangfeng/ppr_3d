#pragma once

#include "algebra/vector_operations.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace wfem {

struct minres_options {
    std::size_t maximum_iterations{0};
    double relative_tolerance{1.0e-5};
    double absolute_tolerance{1.0e-7};
    bool use_jacobi_preconditioner{true};
    bool print_iteration_history{true};
    double symmetry_tolerance{1.0e-10};
    std::size_t residual_check_interval{1};
    std::size_t progress_interval{256};
};

struct minres_result {
    std::vector<double> solution;
    bool converged{false};
    std::size_t iterations{0};
    double initial_residual_norm{0.0};
    double final_residual_norm{0.0};
    double relative_residual_norm{0.0};
};

/**
 * @brief MINRES for real symmetric matrices with optional Jacobi scaling.
 *
 * With Jacobi enabled, the method applies MINRES to
 *
 *   D^{-1/2} A D^{-1/2} y = D^{-1/2} b,  x = D^{-1/2} y,
 *
 * where D=diag(|A|) is the absolute diagonal.  Using the absolute values
 * makes D positive definite even when A is indefinite, while preserving the
 * symmetry of the scaled Lanczos operator.  The reported residual is always
 * the unscaled residual ||b-Ax||_2.
 */
class minres_solver {
public:
    template <typename MatrixType>
    [[nodiscard]] static minres_result solve(const MatrixType &matrix,
                                             const std::vector<double> &rhs,
                                             const minres_options &options = {}) {
        const std::vector<double> initial_guess(rhs.size(), 0.0);
        return solve(matrix, rhs, initial_guess, options);
    }

    template <typename MatrixType>
    [[nodiscard]] static minres_result solve(const MatrixType &matrix,
                                             const std::vector<double> &rhs,
                                             const std::vector<double> &initial_guess,
                                             const minres_options &options = {}) {
        validate_inputs(matrix, rhs, initial_guess, options);
        if (!matrix.is_symmetric(options.symmetry_tolerance)) {
            throw std::invalid_argument("minres_solver: matrix is not symmetric within tolerance.");
        }

        const std::size_t n = matrix.rows();
        const std::size_t maximum_iterations = options.maximum_iterations == 0
                                                   ? std::max<std::size_t>(1, 10 * n)
                                                   : options.maximum_iterations;

        std::vector<double> inverse_sqrt_diagonal(n, 1.0);
        if (options.use_jacobi_preconditioner) {
            const std::vector<double> diagonal = matrix.diagonal();
            for (std::size_t i = 0; i < n; ++i) {
                if (!(std::abs(diagonal[i]) > 0.0) || !std::isfinite(diagonal[i])) {
                    throw std::runtime_error(
                        "minres_solver: Jacobi preconditioner requires a finite nonzero diagonal.");
                }
                inverse_sqrt_diagonal[i] = 1.0 / std::sqrt(std::abs(diagonal[i]));
            }
        }

        const auto scale = [&inverse_sqrt_diagonal](const std::vector<double> &value) {
            std::vector<double> result(value.size(), 0.0);
            for (std::size_t i = 0; i < value.size(); ++i) {
                result[i] = inverse_sqrt_diagonal[i] * value[i];
            }
            return result;
        };
        const auto scaled_multiply = [&matrix,
                                      &inverse_sqrt_diagonal](const std::vector<double> &value) {
            std::vector<double> scaled_input(value.size(), 0.0);
            for (std::size_t i = 0; i < value.size(); ++i) {
                scaled_input[i] = inverse_sqrt_diagonal[i] * value[i];
            }
            const std::vector<double> product = matrix.multiply(scaled_input);
            std::vector<double> result(product.size(), 0.0);
            for (std::size_t i = 0; i < product.size(); ++i) {
                result[i] = inverse_sqrt_diagonal[i] * product[i];
            }
            return result;
        };

        minres_result result;
        result.solution = initial_guess;
        const double rhs_norm = l2_norm(rhs);
        // Report the actual relative residual even when ||b|| is below one.
        // For a zero right-hand side, report the absolute residual instead.
        const double normalizing_norm = rhs_norm > 0.0 ? rhs_norm : 1.0;
        const double stopping_tolerance =
            std::max(options.absolute_tolerance, options.relative_tolerance * rhs_norm);

        result.final_residual_norm = residual_norm(matrix, rhs, result.solution);
        result.initial_residual_norm = result.final_residual_norm;
        result.relative_residual_norm = result.final_residual_norm / normalizing_norm;
        const auto started = std::chrono::steady_clock::now();
        print_residual(options, 0, result.final_residual_norm, result.relative_residual_norm,
                       stopping_tolerance, 0.0);
        if (result.final_residual_norm <= stopping_tolerance) {
            result.converged = true;
            return result;
        }

        const std::vector<double> initial_product = matrix.multiply(result.solution);
        std::vector<double> initial_residual(rhs.size(), 0.0);
        for (std::size_t i = 0; i < rhs.size(); ++i) {
            initial_residual[i] = rhs[i] - initial_product[i];
        }
        const std::vector<double> scaled_initial_residual = scale(initial_residual);
        std::vector<double> y(result.solution.size(), 0.0);
        for (std::size_t i = 0; i < result.solution.size(); ++i) {
            y[i] = result.solution[i] / inverse_sqrt_diagonal[i];
        }
        double beta = l2_norm(scaled_initial_residual);
        if (!(beta > 0.0) || !std::isfinite(beta)) {
            throw std::runtime_error("minres_solver: invalid initial Lanczos norm.");
        }

        std::vector<double> r1(n, 0.0);
        std::vector<double> r2 = scaled_initial_residual;
        std::vector<double> v(n, 0.0);
        std::vector<double> w(n, 0.0);
        std::vector<double> w1(n, 0.0);
        std::vector<double> w2(n, 0.0);
        double old_beta = 0.0;
        double dbar = 0.0;
        double epsln = 0.0;
        double phibar = beta;
        double cs = -1.0;
        double sn = 0.0;

        const double breakdown_tolerance = 100.0 * std::numeric_limits<double>::epsilon() * beta;
        for (std::size_t iteration = 1; iteration <= maximum_iterations; ++iteration) {
            for (std::size_t i = 0; i < n; ++i) {
                v[i] = r2[i] / beta;
            }

            std::vector<double> next = scaled_multiply(v);
            if (iteration >= 2) {
                for (std::size_t i = 0; i < n; ++i) {
                    next[i] -= (beta / old_beta) * r1[i];
                }
            }
            const double alpha = dot_product(v, next);
            for (std::size_t i = 0; i < n; ++i) {
                next[i] -= (alpha / beta) * r2[i];
            }
            r1 = r2;
            r2 = next;
            old_beta = beta;
            beta = l2_norm(r2);

            const double old_epsilon = epsln;
            const double delta = cs * dbar + sn * alpha;
            const double gbar = sn * dbar - cs * alpha;
            epsln = sn * beta;
            dbar = -cs * beta;
            const double gamma = std::hypot(gbar, beta);
            if (!(gamma > 0.0) || !std::isfinite(gamma)) {
                break;
            }
            cs = gbar / gamma;
            sn = beta / gamma;
            const double phi = cs * phibar;
            phibar = sn * phibar;

            w1 = w2;
            w2 = w;
            for (std::size_t i = 0; i < n; ++i) {
                w[i] = (v[i] - old_epsilon * w1[i] - delta * w2[i]) / gamma;
                y[i] += phi * w[i];
            }

            result.iterations = iteration;
            const bool breakdown = !(beta > breakdown_tolerance) || !std::isfinite(beta);
            const bool report =
                options.print_iteration_history &&
                iteration % std::max<std::size_t>(1, options.progress_interval) == 0;
            const bool check =
                iteration % std::max<std::size_t>(1, options.residual_check_interval) == 0 ||
                iteration == maximum_iterations || breakdown || report;
            if (check) {
                result.solution = scale(y);
                result.final_residual_norm = residual_norm(matrix, rhs, result.solution);
                result.relative_residual_norm = result.final_residual_norm / normalizing_norm;
                result.converged = result.final_residual_norm <= stopping_tolerance;
                if (report || result.converged || breakdown || iteration == maximum_iterations)
                    print_residual(
                        options, iteration, result.final_residual_norm,
                        result.relative_residual_norm, stopping_tolerance,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                            .count());
                if (result.converged) return result;
            }
            if (beta <= breakdown_tolerance) {
                break;
            }
            if (!(beta > 0.0) || !std::isfinite(beta)) {
                break;
            }
        }

        // Every exit reports the residual of the returned iterate, including
        // early Lanczos termination between scheduled residual checks.
        result.solution = scale(y);
        result.final_residual_norm = residual_norm(matrix, rhs, result.solution);
        result.relative_residual_norm = result.final_residual_norm / normalizing_norm;
        result.converged = result.final_residual_norm <= stopping_tolerance;
        return result;
    }

private:
    template <typename MatrixType>
    static void validate_inputs(const MatrixType &matrix,
                                const std::vector<double> &rhs,
                                const std::vector<double> &initial_guess,
                                const minres_options &options) {
        if (!matrix.is_compressed()) {
            throw std::invalid_argument("minres_solver: matrix must be compressed.");
        }
        if (matrix.rows() != matrix.columns()) {
            throw std::invalid_argument("minres_solver: matrix must be square.");
        }
        if (rhs.size() != matrix.rows() || initial_guess.size() != matrix.columns()) {
            throw std::invalid_argument("minres_solver: vector size mismatch.");
        }
        if (!all_finite(rhs) || !all_finite(initial_guess)) {
            throw std::invalid_argument("minres_solver: non-finite input vector.");
        }
        if (!std::isfinite(options.relative_tolerance) || options.relative_tolerance < 0.0 ||
            !std::isfinite(options.absolute_tolerance) || options.absolute_tolerance < 0.0 ||
            !std::isfinite(options.symmetry_tolerance) || options.symmetry_tolerance < 0.0) {
            throw std::invalid_argument("minres_solver: invalid solver tolerance.");
        }
    }

    template <typename MatrixType>
    [[nodiscard]] static double residual_norm(const MatrixType &matrix,
                                              const std::vector<double> &rhs,
                                              const std::vector<double> &solution) {
        const std::vector<double> product = matrix.multiply(solution);
        std::vector<double> residual(rhs.size(), 0.0);
        for (std::size_t i = 0; i < rhs.size(); ++i) {
            residual[i] = rhs[i] - product[i];
        }
        return l2_norm(residual);
    }

    static void print_residual(const minres_options &options,
                               const std::size_t iteration,
                               const double residual,
                               const double relative,
                               const double target,
                               const double seconds) {
        if (options.print_iteration_history) {
            std::cout << "MINRES iteration " << std::setw(5) << iteration
                      << ": residual = " << std::setprecision(16) << residual
                      << " relative=" << relative << " target=" << target
                      << " elapsed_s=" << seconds << std::endl;
        }
    }
};

} // namespace wfem
