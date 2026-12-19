#pragma once
#include "glc/clusters.hpp"
namespace glc {
// Endpoint lists suffice to enumerate interaction supports.
struct SupportGeometry {
    struct Term {
        std::vector<Site> sites;
    };
    std::vector<Term> terms;
};
std::vector<Site> cluster_sites(const SupportGeometry &, const Cluster &);
Canonical canonicalize(const SupportGeometry &, Cluster);
Cluster support_representative(const SupportGeometry &, Cluster, const SymmetryInfo *);
std::vector<Cluster> enumerate_supports(const SupportGeometry &, std::size_t, const Limits &,
                                        Progress, ClusterFilter, EnumerationStats &,
                                        bool marked = false, const SymmetryInfo *orbits = nullptr);
// Unpruned connected geometry, with no Taylor-order bound.
std::vector<Cluster> enumerate_connected_supports(const SupportGeometry &, std::size_t,
    const Limits &,Progress, EnumerationStats &, const SymmetryInfo *);
} // namespace glc
