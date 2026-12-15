// Example 2. Boundary-corrected curl recovery for a quadratic Maxwell field.
#include "analysis/postprocessor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Vec = std::array<double, 3>;
using Vector = std::vector<double>;

Vec field(double x, double y, double z) {
    return {{(-1.0 / 3) * y * z, (-1.0 / 3) * x * z, (2.0 / 3) * x * y}};
}

Vec forcing(double x, double y, double z) {
    const auto E = field(x, y, z);
    return {{-E[0], -E[1], -E[2]}}; // curl curl E = 0, k = 1
}

Vec exact_curl(wfem::Point3 p) {
    return {{p.x, -p.y, 0.0}};
}

double dot(const Vec &v, const Vec &w) {
    return v[0] * w[0] + v[1] * w[1] + v[2] * w[2];
}

// Three-point Gauss integration on oriented boundary edges.
// In family 2, D1 uses the weight 2t - 1 on the same parametrization.
Vector boundary_moments(const wfem::edge_basis &basis) {
    constexpr double nodes[] = {0.1127016653792583115, 0.5, 0.8872983346207416885};
    constexpr double weights[] = {5.0 / 18, 4.0 / 9, 5.0 / 18};
    const auto &topology = basis.topology();
    const auto &points = basis.mesh().node();
    Vector trace(basis.number_of_dofs(), 0.0);
    for (std::size_t e = 0; e < topology.number_of_edges(); ++e) {
        if (!topology.is_boundary_edge(e)) continue;
        const auto vertices = topology.edge_nodes(e);
        const auto a = points[vertices[0]], b = points[vertices[1]];
        const Vec d{{b.x - a.x, b.y - a.y, b.z - a.z}};
        for (int q = 0; q < 3; ++q) {
            const double t = nodes[q];
            const auto E = field(a.x + t * d[0], a.y + t * d[1], a.z + t * d[2]);
            const double value = weights[q] * dot(E, d);
            trace[basis.edge_dof(e)] += value;
            if (basis.family() == 2) trace[basis.edge_dof(e, 1)] += value * (2 * t - 1);
        }
    }
    return trace;
}

struct DiscreteProblem {
    wfem::constrained_system system;
    wfem::minres_result primary;
};

// Retain the free-to-boundary block for the auxiliary solve. The original
// matrix is needed only here, to check the unmodified equations on free DOFs.
DiscreteProblem solve_maxwell(const wfem::edge_basis &basis, const wfem::minres_options &options) {
    auto assembly = wfem::assemble_maxwell(basis.mesh(), basis, forcing);
    const auto original = wfem::sparse_matrix_csr::from_coo(assembly.matrix);
    const Vector load = assembly.rhs;
    const auto trace = boundary_moments(basis);
    DiscreteProblem problem;
    problem.system = wfem::constrain_system(assembly, basis);
    for (const auto &a : problem.system.free_boundary)
        assembly.rhs[a.row] -= a.value * trace[a.column];

    auto &primary = problem.primary;
    primary = wfem::minres_solver::solve(problem.system.matrix, assembly.rhs, options);
    if (!primary.converged) throw std::runtime_error("Maxwell MINRES failed to converge");
    for (std::size_t i = 0; i < trace.size(); ++i)
        primary.solution[i] += trace[i];

    const auto action = original.multiply(primary.solution);
    double residual2 = 0.0, rhs2 = 0.0;
    for (std::size_t i = 0; i < trace.size(); ++i) {
        if (problem.system.boundary[i]) {
            if (!(std::abs(primary.solution[i] - trace[i]) <= 1e-14))
                throw std::runtime_error("Boundary moment mismatch");
        } else {
            const double r = action[i] - load[i];
            residual2 += r * r;
            rhs2 += assembly.rhs[i] * assembly.rhs[i];
        }
    }
    const double target =
        std::max(options.absolute_tolerance, options.relative_tolerance * std::sqrt(rhs2));
    if (!(std::sqrt(residual2) <= 1.2 * target))
        throw std::runtime_error("Free-row residual check failed");
    return problem;
}

struct Errors {
    std::size_t edges = 0;
    std::array<double, 3> squared{};

    void add(const Vec &exact, const std::array<Vec, 3> &values, double weight) {
        ++edges;
        for (int m = 0; m < 3; ++m) {
            Vec diff{};
            for (int i = 0; i < 3; ++i)
                diff[i] = values[m][i] - exact[i];
            squared[m] += weight * dot(diff, diff);
        }
    }
};

void run(int level, int family) {
    wfem::minres_options options;
    options.relative_tolerance = 1e-11;
    options.absolute_tolerance = 1e-14;
    options.maximum_iterations = 40000;
    options.residual_check_interval = 32;
    options.print_iteration_history = false;

    const auto mesh = wfem::tetrahedron_mesh::cartesian_kuhn_level(level);
    const wfem::edge_basis basis(mesh, family);
    std::cerr << "F" << family << " L" << level << " | " << mesh.number_of_cells()
              << " tetrahedra | assembling and solving Maxwell\n";
    const auto problem = solve_maxwell(basis, options);
    const auto &solution = problem.primary.solution;
    std::cerr << "  Primary solve completed. Recovering curls and solving for compensation.\n";
    const wfem::patch_recovery recovery(mesh, basis.first_basis(), family);
    const auto raw = recovery.recover(wfem::zeroth_moments(basis, solution));
    const auto post = wfem::postprocess(mesh, basis, recovery, problem.system, solution, options);

    // The exact curl enters only when measuring the errors of the three methods.
    const double h = mesh.structured_cell_size();
    std::array<Errors, 3> errors{};
    for (std::size_t e = 0; e < basis.topology().number_of_edges(); ++e) {
        if (basis.topology().is_boundary_edge(e)) continue;
        const Vec exact = exact_curl(recovery.midpoint(e));
        const std::array<Vec, 3> curls{{raw.original[e], raw.paired[e], post.correction.curls[e]}};
        errors[0].add(exact, curls, h * h * h);
        errors[recovery.is_one_sided(e) ? 2 : 1].add(exact, curls, h * h * h);
    }

    const auto &primary = problem.primary;
    const auto &lift = post.correction.lift;
    const char *regions[] = {"all", "paired", "one_sided"};
    std::cout << std::setprecision(17)
              << "family,level,region,edges,original,paired,corrected,"
                 "primary_iterations,primary_relres,lift_iterations,lift_relres,width_cubes\n";
    for (int r = 0; r < 3; ++r) {
        const auto &group = errors[r];
        if (!group.edges) throw std::runtime_error("Empty edge group");
        std::cout << family << ',' << level << ',' << regions[r] << ',' << group.edges;
        for (double v : group.squared) {
            if (!std::isfinite(v)) throw std::runtime_error("Nonfinite recovery error");
            std::cout << ',' << std::sqrt(v);
        }
        std::cout << ',' << primary.iterations << ',' << primary.relative_residual_norm << ','
                  << lift.iterations << ',' << lift.relative_residual_norm << ','
                  << post.width_cubes << '\n';
    }
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 3 || std::string(argv[1]).size() != 1 || std::string(argv[2]).size() != 1 ||
        argv[1][0] < '2' || argv[1][0] > '7' || argv[2][0] < '1' || argv[2][0] > '2') {
        std::cerr << "Usage: quadratic LEVEL FAMILY  (LEVEL=2..7, FAMILY=1 or 2)\n";
        return 2;
    }
    try {
        run(argv[1][0] - '0', argv[2][0] - '0');
    } catch (const std::exception &ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 1;
    }
    return 0;
}
