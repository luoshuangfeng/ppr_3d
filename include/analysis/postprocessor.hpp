#pragma once

#include "algebra/minres.hpp"
#include "algebra/sparse_matrix_csr.hpp"
#include "analysis/curl_derivative.hpp"
#include "analysis/patch_recovery.hpp"
#include "assembly/assemble_maxwell.hpp"

namespace wfem {

// Keep the free-to-boundary coupling of the same Maxwell matrix used for E_h.
struct constrained_system {
    sparse_matrix_csr matrix;
    std::vector<sparse_matrix_coo::entry> free_boundary;
    std::vector<unsigned char> boundary;
};

inline constrained_system constrain_system(MaxwellAssembly &assembly, const edge_basis &basis) {
    const auto size = basis.number_of_dofs();
    constrained_system system;
    system.boundary.assign(size, false);
    for (auto dof : basis.boundary_dofs())
        system.boundary[dof] = true;
    sparse_matrix_coo constrained(size, size);
    constrained.reserve(assembly.matrix.nonzero_count());
    for (const auto &entry : assembly.matrix.entries()) {
        if (!system.boundary[entry.row] && !system.boundary[entry.column])
            constrained.add(entry.row, entry.column, entry.value);
        else if (!system.boundary[entry.row] && system.boundary[entry.column])
            system.free_boundary.push_back(entry);
    }
    // Release the unconstrained COO before compression and CSR allocation.
    assembly.matrix = sparse_matrix_coo(size, size);
    for (std::size_t dof = 0; dof < size; ++dof)
        if (system.boundary[dof]) {
            constrained.add(dof, dof, 1.0);
            assembly.rhs[dof] = 0.0;
        }
    constrained.compress();
    system.matrix = sparse_matrix_csr::from_coo(constrained);
    return system;
}

// The second family uses two moments in the solve. Projection onto the
// complement of discrete gradients eliminates the first-moment rows.
inline std::vector<double> zeroth_moments(const edge_basis &basis,
                                          const std::vector<double> &values) {
    if (values.size() != basis.number_of_dofs())
        throw std::invalid_argument("FE vector size mismatch");
    std::vector<double> moments(basis.topology().number_of_edges());
    for (std::size_t edge = 0; edge < moments.size(); ++edge)
        moments[edge] = values[basis.edge_dof(edge)];
    return moments;
}

struct correction_result {
    std::vector<patch_recovery::V> curls;
    minres_result lift;
};

// Impose the estimated boundary moments, solve for the lift, then remove
// the local one-sided term on free edges without a reflected patch.
inline correction_result apply_correction(const edge_basis &basis,
                                          const patch_recovery &recovery,
                                          const constrained_system &system,
                                          const std::vector<double> &solution,
                                          const std::vector<patch_recovery::B> &estimates,
                                          const minres_options &solver_options) {
    const auto edges = basis.topology().number_of_edges();
    const auto ndof = basis.number_of_dofs();
    if (estimates.size() != edges || solution.size() != ndof || system.matrix.rows() != ndof)
        throw std::invalid_argument("correction input size mismatch");
    const double h = basis.mesh().structured_cell_size();
    std::vector<double> boundary_values(ndof, 0.0), rhs(ndof, 0.0);
    for (std::size_t edge = 0; edge < edges; ++edge)
        if (basis.topology().is_boundary_edge(edge))
            boundary_values[basis.edge_dof(edge)] =
                h * h * h * patch_recovery::beta(estimates[edge], recovery.edge_mask(edge));
    // Second-family D1 values remain zero, including on physical boundary edges.
    for (const auto &entry : system.free_boundary)
        rhs[entry.row] -= entry.value * boundary_values[entry.column];
    correction_result out;
    out.lift = minres_solver::solve(system.matrix, rhs, solver_options);
    if (!out.lift.converged) throw std::runtime_error("boundary lift MINRES did not converge");
    std::vector<double> lifted(solution);
    for (std::size_t dof = 0; dof < ndof; ++dof)
        lifted[dof] += boundary_values[dof] + out.lift.solution[dof];
    out.curls = recovery.recover(zeroth_moments(basis, lifted)).paired;
    for (std::size_t edge = 0; edge < edges; ++edge)
        if (recovery.is_one_sided(edge)) {
            const auto main = recovery.boundary_main_term(edge, estimates[edge]);
            for (int axis = 0; axis < 3; ++axis)
                out.curls[edge][axis] -= main[axis];
        }
    return out;
}

struct postprocess_result {
    correction_result correction;
    std::vector<patch_recovery::B> estimates;
    int width_cubes = 0;
    double physical_width = 0;
};

// Public computable postprocessor: no exact solution or exact derivatives enter.
inline postprocess_result postprocess(const tetrahedron_mesh &mesh,
                                      const edge_basis &basis,
                                      const patch_recovery &recovery,
                                      const constrained_system &system,
                                      const std::vector<double> &solution,
                                      const minres_options &solver_options,
                                      int width_cubes = 0) {
    std::vector<patch_recovery::V> cell_curls(mesh.number_of_cells());
    for (std::size_t cell = 0; cell < cell_curls.size(); ++cell)
        cell_curls[cell] = basis.interpolate_curl(cell, solution);
    postprocess_result out;
    const auto edges = basis.topology().number_of_edges();
    out.estimates.resize(edges);
    const curl_derivative derivative(mesh, cell_curls, width_cubes);
    out.width_cubes = derivative.width_cubes();
    out.physical_width = derivative.physical_width();
    for (std::size_t edge = 0; edge < edges; ++edge) {
        if (basis.topology().is_boundary_edge(edge) || recovery.is_one_sided(edge))
            out.estimates[edge] = derivative.evaluate(recovery.midpoint(edge));
    }
    out.correction =
        apply_correction(basis, recovery, system, solution, out.estimates, solver_options);
    return out;
}

} // namespace wfem
