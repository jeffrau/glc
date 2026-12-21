#pragma once
#include "glc/clusters.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <string>
namespace glc::local_detail {
// For a thermal trace or product reference every linked child is connected
// by the operator supports. Frozen interactions of an Ising reference can
// provide additional links, so never call this for the ordinary Ising path.
template <class Support>
inline std::vector<Cluster>
local_children(const Support &p, const Cluster &c,
               std::size_t max_children = std::numeric_limits<std::size_t>::max(),
               const char *limit = "max_local_workspace_bytes") {
    if (c.size() >= std::numeric_limits<std::uint64_t>::digits)
        throw std::logic_error("local support exceeds child mask");
    using Mask = std::uint64_t;
    const Mask all = (Mask{1} << c.size()) - 1;
    std::vector<Mask> adjacent(c.size());
    for (std::size_t i = 0; i < c.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            for (auto a : p.terms[c[i].term].sites)
                for (auto b : p.terms[c[j].term].sites)
                    if (a.basis == b.basis && a.cell + c[i].origin == b.cell + c[j].origin) {
                        adjacent[i] |= Mask{1} << j;
                        adjacent[j] |= Mask{1} << i;
                    }
    std::vector<Mask> masks;
    auto grow = [&](auto &self, Mask chosen, Mask available, Mask frontier) -> void {
        if (chosen != all) {
            if (masks.size() >= max_children)
                throw std::runtime_error(std::string("connected subsets exceed ") + limit);
            masks.push_back(chosen);
        }
        // Either include the next neighbor now or forbid it in each
        // remaining sibling. This visits each connected subset once.
        while (frontier) {
            int j = std::countr_zero(frontier);
            Mask bit = Mask{1} << j;
            available &= ~bit;
            frontier &= ~bit;
            self(self, chosen | bit, available, frontier | (available & adjacent[j]));
        }
    };
    Mask remaining = all;
    while (remaining) {
        int root = std::countr_zero(remaining);
        remaining &= remaining - 1;
        grow(grow, Mask{1} << root, remaining, remaining & adjacent[root]);
    }
    // Keep the exact same order and repeated embeddings as proper_subsets.
    std::sort(masks.begin(), masks.end());
    std::vector<Cluster> out;
    out.reserve(masks.size());
    for (Mask mask : masks) {
        auto &child = out.emplace_back();
        child.reserve(std::popcount(mask));
        for (; mask; mask &= mask - 1)
            child.push_back(c[std::countr_zero(mask)]);
    }
    return out;
}
} // namespace glc::local_detail
