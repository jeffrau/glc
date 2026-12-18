#pragma once
#include "glc/particle_grading.hpp"

namespace glc {
// Call only with frames produced by resolve_particle_grading for this model.
// All Hamiltonian and probe operators use exactly the same local phases.
Prepared prepare_pair_operators(const Model &, const Observable &, const Reference &,
                                const std::vector<ParticleFrame> &);
} // namespace glc
