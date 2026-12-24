#pragma once
#include "glc/local_clusters.hpp"

namespace glc::experimental {
struct Plane {
    Cell normal{};
    Real offset = 0;
};
struct RenyiRequest {
    std::vector<Plane> planes;
    std::vector<int> indices;
};
struct RenyiResult {
    std::vector<Series> values;
    std::size_t clusters = 0, solves = 0, masks = 0, states = 0, workspace = 0;
    std::size_t finite_solves = 0, contractions = 0, largest_block = 0;
    std::size_t rejected_extensions = 0, pruned_bridges = 0;
    bool bridge_rule = false;
    int workers = 1;
    Real residual = 0;
};
RenyiResult renyi_entropy(const Model &, const Reference &, int, const RenyiRequest &, Limits,
                          Progress);
RenyiResult renyi_entropy(const CompiledModel &, int, const RenyiRequest &, Limits, Progress);
} // namespace glc::experimental
