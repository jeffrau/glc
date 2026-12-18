#pragma once
#include "finite_kernels.hpp"
#include "glc/pairs.hpp"

namespace glc::experimental {
// Additional complex entries beyond the ordinary pair-solver estimate.
// Count the joint trial and wave histories, vacuum vectors, square polar
// factors and rectangular source rotations. Products use wide arithmetic.
inline long double additional_history(long double d, long double width, long double probes,
                                      std::size_t order) {
    return (order + 1.L) * (d * (2 * width + 4) + 24 * width * width + 8 * width * probes);
}

using Raise = std::vector<int>; // row reached from each product ket, -1 if forbidden
FinitePair finite_coupled(const PairBasis &, const std::vector<Real> &, const Sparse &, std::size_t,
                          const std::vector<Sparse> &, const std::vector<Raise> &);
FinitePair finite_coupled(const Basis &, const std::vector<Real> &, const Sparse &, std::size_t,
                          const std::vector<Sparse> &);
// Centered active trial columns for a fixed exterior spin. The returned
// conditional block uses absolute energies for the exterior single and
// subtracts the isolated exterior energy from its pair block.
std::vector<Matrix> exterior_trials(const Basis &, const std::vector<Real> &, const Sparse &,
                                    std::size_t);
FinitePair coupled_exterior(const Basis &, const std::vector<Real> &, const Sparse &, std::size_t,
                            bool two, const std::vector<Matrix> &);
} // namespace glc::experimental
