#pragma once
#include "glc/local_clusters.hpp"
#include "thermal_blocks.hpp"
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
    using Pair = std::pair<std::size_t, std::size_t>;
    std::optional<std::map<Pair, std::size_t>> selected;
    void select(const ThermalPairs &pairs) {
        if (!pairs)
            return;
        if (field_order != 2)
            throw std::invalid_argument("selected susceptibilities require field_order=2");
        selected.emplace();
        for (auto [i, j] : *pairs) {
            if (i > j)
                std::swap(i, j);
            if (j >= names.size() ||
                !selected->emplace(Pair{i,j}, names.size() + selected->size()).second)
                throw std::invalid_argument("invalid or duplicate thermal pair");
        }
    }
    std::optional<std::size_t> pair(std::size_t i, std::size_t j) const {
        if (i > j)
            std::swap(i, j);
        if (!selected)
            return names.size() + i * (2 * names.size() - i + 1) / 2 + j - i;
        auto it = selected->find({i,j});
        if (it == selected->end())
            return {};
        return it->second;
    }
    template<class F> void each_pair(F f) const {
        if (selected) {
            for (auto &[key, index] : *selected)
                f(key.first, key.second, index);
        } else {
            for (std::size_t i = 0; i < names.size(); ++i)
                for (std::size_t j = i; j < names.size(); ++j)
                    f(i, j, *pair(i, j));
        }
    }
    std::size_t count() const {
        if (selected)
            return names.size() + selected->size();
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
// h is minus the physical Hamiltonian in the assembled cluster basis.
Trace trace_insertions(const Sparse &h, const Operators &, const Batch &,
                       const std::vector<bool> &skip, std::size_t order, const Limits &);
class WorkTimer;
Trace trace(const Prepared &, const Batch &, const TracePlan &, const Cluster &, const Basis &,
            std::size_t, const Limits &, WorkTimer &);
ThermalResult expand(const Prepared &, const Batch *, std::size_t, Limits, Progress);
SymmetryInfo plan(const Prepared &, const Batch *, TracePlan &, const Limits &);
ThermalResult local_response(const CompiledModel &, const LocalRequest &, std::size_t, Progress);
} // namespace glc::thermal_detail
