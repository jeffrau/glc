#pragma once
#include "internal_symmetry.hpp"
#include <memory>

namespace glc::local_detail {
// A packet contains a complete invariant subspace. A packet may be
// larger than a single energy level, never smaller than the action on it.
struct RepresentationPlan {
    struct Packet {
        Labels levels, raw;
        std::vector<std::pair<int, int>> characters;
        std::vector<Labels> matrices; // each row-major over F_65537
        int twice_j = -1;
    };
    std::vector<std::vector<Packet>> packets;
    std::vector<Labels> packet_of;
    std::vector<std::string> generators;
    std::size_t group_order = 0;
    bool su2 = false;
};
struct RepresentationCheck {
    std::size_t comparisons = 0, peak_rank_columns = 0, peak_entries = 0;
    bool limited = false;
    bool prove(const CompiledModel &, const std::vector<Site> &, int, std::size_t);
};
void verify_representations(CompiledModel &, const InternalSymmetry &, const Supports &,
                            const std::vector<Matrix> &, std::size_t);
Labels physical_permutation(const LocalSystem &, const InternalAction &);
} // namespace glc::local_detail
