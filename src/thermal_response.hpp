#pragma once
#include "glc/local_clusters.hpp"
#include <map>

namespace glc::thermal_detail {
// Operators with zero support are absent. Channel indices retain their
// request order in every graph colour and every finite trace.
using Sources = std::vector<std::map<std::size_t, Matrix>>;
struct Batch {
    std::vector<std::string> names;
    Sources sources;
    const CompiledModel *local = nullptr;
    std::size_t workspace_bytes = 0;
    std::size_t field_order = 2;
    std::size_t count() const {
        if (field_order > 2)
            return field_order;
        return names.size() + names.size() * (names.size() + 1) / 2;
    }
};
struct Trace {
    Series log_z;
    std::vector<Series> derivatives;
    std::size_t largest_block = 0, components = 0, workspace = 0;
};
std::optional<std::vector<Series>> path(const Prepared &, const Batch &, const Cluster &,
                                        std::size_t, bool);
class WorkTimer;
Trace trace(const Prepared &, const Batch &, const Cluster &, const Basis &, std::size_t,
            const Limits &, WorkTimer &);
ThermalResult expand(const Prepared &, const Batch *, std::size_t, Limits, Progress);
SymmetryInfo plan(const Prepared &, const Batch &, const Limits &);
ThermalResult local_response(const CompiledModel &, const LocalRequest &, std::size_t, Progress);
} // namespace glc::thermal_detail
