#pragma once
#include "nlce_space.hpp"

namespace glc::experimental::nlce_detail {
// A real isometry from one irreducible row into product states. A product
// state can occur in several columns even within the same symmetry block.
struct ThermalProjection {
    struct Entry {
        Real value;
        int column, next;
    };
    std::vector<int> head, support;
    std::vector<Entry> entries;
    int dimension = 0;
    template <class F> void row(int x, F emit) const {
        for (int i = head[x]; i != -1; i = entries[i].next)
            emit(entries[i].column, entries[i].value);
    }
};
struct SectorSizes {
    Size workspace = 0, component = 0, largest = 0, entries = 0, permutation_sites = 0;
    Size reused_components = 0, reused_states = 0, generators = 0;
    std::map<Size, Size> blocks;
};
using SectorConsumer =
    std::function<void(const ThermalProjection &, const std::vector<std::vector<int>> &)>;
using Perm = std::vector<int>;
std::vector<Perm> site_involutions(const Space &, const Perm &tags);
std::vector<Perm> permutations(const Space &);
SectorSizes thermal_sectors(const Space &, const NLCERequest &, const SectorConsumer & = {},
                            Size max_entries = 0);
} // namespace glc::experimental::nlce_detail
