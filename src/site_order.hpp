#pragma once
#include "glc/clusters.hpp"

namespace glc {
// Capacity of the enumerated site support, independent of the Taylor order.
inline constexpr std::size_t max_induced_sites = 23;

// Hopping and a general expectation can touch one more site than the
// perturbative order. Pure energies retain their tighter support test.
inline bool prefer_ising_sites(std::size_t order, bool energy_only, bool ordinary_sector) {
    return ordinary_sector && (energy_only || order < max_induced_sites);
}

// Each active site must leave its reference level and return. Every V
// changes at most one site in the onsite case, two in the general case.
// Count probe and external-state incidences separately from V.
struct SiteOrder {
    bool onsite = false;
    std::size_t limit = 0;
    std::size_t sites(std::size_t power, std::size_t external_changes = 0) const {
        return onsite ? (power + external_changes) / 2 : power + external_changes / 2;
    }
};
SiteOrder site_order(const Prepared &, const Limits &, std::size_t order,
                     std::size_t external_changes, bool excitations);
} // namespace glc
