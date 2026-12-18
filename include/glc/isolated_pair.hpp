#pragma once
#include "glc/pairs.hpp"

namespace glc {
// A projected pair Hamiltonian, including the motion of both particles.
// It is not an irreducible interaction for a scattering solver.
struct IsolatedPairResult {
    GroundResult ground;
    PairInteraction shell;
    std::vector<ParticleFrame> grading;
    Real bare_energy = 0, separation = 0; // distance to the nearest bare free-pair energy
    std::string status;                   // relative to the free channels at lambda=0
};

struct IsolatedPairPoint {
    Vec3 q;
    std::vector<PairPole> poles;
    std::vector<Matrix> total_tensor;
};

IsolatedPairResult isolated_pair(const Model &, const Observable &, const Reference &,
                                 Real bare_energy, std::size_t order, Limits = {}, Progress = {},
                                 const std::vector<Observable> &probes = {},
                                 const ParticleNumbers &numbers = {});
IsolatedPairPoint isolated_pair_series(const Model &, const IsolatedPairResult &, Vec3 q);
} // namespace glc
