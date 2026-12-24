#pragma once
#include "glc/local_clusters.hpp"

namespace glc::local_detail {
// Bit i permits an occupation change on endpoint i, conditional on the
// opposite endpoint being occupied. Indexed in compiled term order.
struct OccupationRules {
    std::vector<unsigned> changes;
    // A block empty at both ends of a connected walk needs two flips.
    // Products in the PCAT metric, pivot and normalization join walks
    // at equal labels. This bounds linked weights, never virtual states.
    static std::size_t vertex_limit(std::size_t order, int particles) {
        return order / 2 + particles;
    }
    static std::size_t minimum_order(std::size_t vertices, std::size_t particles) {
        return vertices > particles ? 2 * (vertices - particles) : 0;
    }
    std::string certify(const CompiledModel &, std::size_t budget);
    bool reachable(const CompiledModel &, const Cluster &, const std::vector<Site> &,
                   int particles) const;
};
} // namespace glc::local_detail
