#pragma once
#include "glc/static_response.hpp"

namespace glc::experimental {
using MomentRow = std::vector<Complex>;
struct GroundMoments {
    std::vector<std::string> channels;
    std::vector<StaticComponent> components;
    std::vector<MomentRow> means;
    std::map<int, std::map<HoppingKey, MomentRow>> moments;
    std::size_t solves = 0, compact = 0, states = 0, workspace = 0;
    std::size_t topologies = 0, embeddings = 0, subtractions = 0, candidates = 0;
    int workers = 1;
    Real residual = 0;
};
GroundMoments ground_moments(const Model &, const Reference &, std::size_t,
                             const std::vector<Observable> &, const std::vector<int> &, Limits,
                             Progress, bool include_means = false);
GroundMoments ground_moments(const CompiledModel &, std::size_t, const std::vector<LocalProbe> &,
                             const std::vector<int> &, Limits, Progress, bool include_means = false);
} // namespace glc::experimental

namespace glc {
// Both series refer to the same finite Hamiltonian. Energy starts at the
// product reference energy supplied by the caller.
std::vector<Vector> finite_vacuum_series(const std::vector<Real> &, const Sparse &, std::size_t,
                                         std::vector<Complex> &);
} // namespace glc
