#pragma once
#include "glc/model.hpp"

namespace glc {
// Local number operators use the physical, descending-m_z basis.
// An empty list or an empty entry requests automatic axial detection.
using ParticleNumbers = std::vector<Matrix>;

struct ParticleFrame {
    bool explicit_number = false;
    Vec3 axis = Vec3::Zero(); // Only defined for the automatic convention.
    Matrix basis;             // Column n has grade n, independent of energy ordering.
    Real vacuum_energy = 0;
    std::vector<Real> gaps;
    Real relative_residual = 0;
    Real double_interaction = 0;
};

inline constexpr const char *particle_grading_warning =
    "Explicit particle grading selects which excitation is continued. Algebraic checks "
    "cannot establish the physical interpretation. Inspect the assigned states, energies "
    "and spin matrix elements before interpreting spectra.";

std::vector<ParticleFrame> resolve_particle_grading(const Model &, const ParticleNumbers & = {},
                                                    const Reference & = {});
} // namespace glc
