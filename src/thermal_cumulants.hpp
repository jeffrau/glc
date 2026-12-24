#pragma once
#include "glc/expansions.hpp"

namespace glc {
struct Cumulants {
    Series log_partition;
    std::vector<std::vector<Series>> series;
    std::size_t clusters = 0, graphs = 0, traces = 0, states = 0, bytes = 0, trees = 0,
                branches = 0;
    std::vector<std::size_t> placements, unique;
    Real cancelled = 0;
    double enumeration_seconds = 0, solve_seconds = 0;
};
std::size_t check_cumulant_storage(const Model &, std::size_t probes, const Limits &);
Cumulants thermal_cumulants(const Model &, int, const std::vector<Observable> &,
                            const std::vector<int> &, const Limits &, Progress);
} // namespace glc
