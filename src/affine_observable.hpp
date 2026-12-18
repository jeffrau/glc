#pragma once
#include "glc/model.hpp"
#include <optional>

namespace glc {
// Exact stored-value affine relation to the complete unrotated onsite H0.
// Absence means inconclusive: use the full expectation-value recursion.
std::optional<Real> affine_reference_observable(const Model &, const Observable &,
                                                 const Reference & = {});
Real reference_observable_coefficient(Real factor, std::size_t order, Real energy);
} // namespace glc
