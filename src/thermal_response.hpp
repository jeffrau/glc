#pragma once
#include "glc/local_clusters.hpp"
#include "thermal_spin_flip.hpp"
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
// Immutable during cluster enumeration and evaluation. The scalar route
// needs only two flags; the batch route uses derivative indices.
struct TracePlan {
    ThermalReversal automatic;
    bool split, zeros;
    std::vector<std::vector<std::pair<std::size_t, ThermalParity>>> sources;
    std::vector<bool> forbidden;
    TracePlan(const Prepared &, const Batch *, const Limits &);
    void consider(const Prepared &, const Batch *, const SymmetryAction &);
    struct Scalar {
        bool odd_trace, split_blocks;
    };
    Scalar scalar(const Cluster &) const;
    std::vector<bool> derivatives(const Batch &, const Cluster &) const;
};
struct Trace {
    Series log_z;
    std::vector<Series> derivatives;
    std::size_t largest_block = 0, components = 0, workspace = 0;
};
std::optional<std::vector<Series>> path(const Prepared &, const Batch &, const Cluster &,
                                        std::size_t, bool);
class WorkTimer;
Trace trace(const Prepared &, const Batch &, const TracePlan &, const Cluster &, const Basis &,
            std::size_t, const Limits &, WorkTimer &);
ThermalResult expand(const Prepared &, const Batch *, std::size_t, Limits, Progress);
SymmetryInfo plan(const Prepared &, const Batch *, TracePlan &, const Limits &);
ThermalResult local_response(const CompiledModel &, const LocalRequest &, std::size_t, Progress);
} // namespace glc::thermal_detail
