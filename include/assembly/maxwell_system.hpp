#pragma once

#include "algebra/sparse_matrix_coo.hpp"
#include "analysis/tetrahedron_quadrature.hpp"
#include "space/tetrahedron_p1_nedelec_basis.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <vector>

namespace wfem {

struct MaxwellAssembly {
    sparse_matrix_coo matrix;
    std::vector<double> rhs;

    explicit MaxwellAssembly(const std::size_t dofs) : matrix(dofs, dofs), rhs(dofs, 0.0) {}
};

} // namespace wfem
