#pragma once
#include "exact_zero.hpp"
#include "glc/clusters.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>

namespace glc {
// Each exposed traceless leaf needs a further operator insertion. One insertion
// touches at most two current leaves, and can only join leaves connected by a
// physical prepared term. Each component therefore needs ceil(size/2) visits.
// Ignoring all other sites, spin selection rules, and source powers weakens the
// bound safely. Repeated existing terms are included in this physical graph.
struct ThermalLeafGeometry {
    std::vector<std::vector<Site>> neighbors;
    explicit ThermalLeafGeometry(const Prepared &p) : neighbors(p.model->atoms.size()) {
        for (const auto &term : p.terms)
            if (term.sites.size() == 2) {
                const auto &a = term.sites[0], &b = term.sites[1];
                neighbors[a.basis].push_back({b.cell - a.cell, b.basis});
                neighbors[b.basis].push_back({a.cell - b.cell, a.basis});
            }
        for (auto &row : neighbors) {
            std::sort(row.begin(), row.end());
            row.erase(std::unique(row.begin(), row.end()), row.end());
        }
    }
    std::size_t minimum_insertions(const std::vector<Site> &leaves) const {
        // The caller supplies sorted distinct exposed sites.
        std::vector<int> parent(leaves.size());
        std::iota(parent.begin(), parent.end(), 0);
        auto root = [&](int a) {
            while (parent[a] != a) {
                parent[a] = parent[parent[a]];
                a = parent[a];
            }
            return a;
        };
        for (std::size_t i = 0; i < leaves.size(); ++i)
            for (const auto &neighbor : neighbors[leaves[i].basis]) {
                Site target{leaves[i].cell + neighbor.cell, neighbor.basis};
                auto at = std::lower_bound(leaves.begin(), leaves.end(), target);
                if (at != leaves.end() && *at == target)
                    parent[root(int(i))] = root(int(at - leaves.begin()));
            }
        std::vector<std::size_t> sizes(leaves.size(), 0);
        for (std::size_t i = 0; i < leaves.size(); ++i)
            ++sizes[root(int(i))];
        std::size_t count = 0;
        for (auto n : sizes)
            count += (n + 1) / 2;
        return count;
    }
};

struct ThermalPrefixTerm {
    bool source_only = false;
    std::array<bool, 2> traceless{};
};
// A rounded zero is insufficient to discard a power. Require exact
// additions (FastTwoSum), pairing opposite magnetic levels first. If any
// addition lost bits we simply decline the certificate.
inline bool thermal_traceless(const Matrix &op, int stride = 1, int dimension = 0) {
    if (!op.size())
        return false;
    if (!dimension)
        dimension = int(op.rows());
    if (op.rows() != op.cols() || op.rows() % dimension)
        return false;
    const int kept = int(op.rows()) / dimension;
    if (stride != 1 && stride != kept)
        return false;
    auto add = [](Real &sum, Real x) {
        const Real next = sum + x;
        const bool exact = std::abs(sum) >= std::abs(x) ? next - sum == x : next - x == sum;
        sum = next;
        return exact;
    };
    for (int i = 0; i < kept; ++i)
        for (int j = 0; j < kept; ++j) {
            Real re = 0, im = 0;
            for (int k = 0; k < dimension; ++k) {
                const int t = k % 2 ? dimension - 1 - k / 2 : k / 2;
                const int offset = t * stride;
                const int step = stride == 1 ? dimension : 1;
                const auto x = op(offset + i * step, offset + j * step);
                if (!add(re, x.real()) || !add(im, x.imag()))
                    return false;
            }
            if (re != 0 || im != 0)
                return false;
        }
    return true;
}

// The first local index varies fastest. In a batch, q is a conservative
// witness for all sources, including those absent from the Hamiltonian.
inline std::vector<ThermalPrefixTerm> thermal_metadata(const Prepared &p) {
    std::vector<ThermalPrefixTerm> metadata;
    metadata.reserve(p.terms.size());
    for (const auto &term : p.terms) {
        auto &item = metadata.emplace_back();
        item.source_only = exact_zero(term.h);
        int stride = 1;
        for (std::size_t i = 0; i < term.sites.size(); ++i) {
            const int dim = p.model->atoms[term.sites[i].basis].twice_spin + 1;
            item.traceless[i] =
                thermal_traceless(term.h, stride, dim) && thermal_traceless(term.q, stride, dim);
            stride *= dim;
        }
    }
    return metadata;
}

// For a reduced weight every selected term occurs at least once and
// no additional support is available. At a degree-one site, vanishing
// partial trace forces its sole term to recur. Charge that instance once
// even when both ends are exposed. Fixed equal-time markers touch sites
// but never cost a beta power. This depends only on the colored graph.
inline std::size_t thermal_reduced_minimum(const Prepared &p, const Cluster &c,
                                           const std::vector<ThermalPrefixTerm> &metadata,
                                           std::size_t markers = 0) {
    const auto terms = c.size() - markers;
    if (metadata.empty())
        return terms;
    std::map<Site, int> degree;
    for (const auto &instance : c)
        for (auto s : p.terms[instance.term].sites)
            ++degree[{s.cell + instance.origin, s.basis}];
    std::size_t minimum = terms;
    for (std::size_t k = 0; k < terms; ++k) {
        const auto &instance = c[k];
        const auto &sites = p.terms[instance.term].sites;
        for (std::size_t j = 0; j < sites.size(); ++j) {
            auto s = sites[j];
            s.cell = s.cell + instance.origin;
            if (metadata[instance.term].traceless[j] && degree.at(s) == 1) {
                ++minimum;
                break;
            }
        }
    }
    return minimum;
}

// A source-only onsite term touches one vertex. Removing such terms leaves
// the other interactions connected. Each removed term can then be put back
// on an existing site. Keep singletons for two insertions at the same site.
// A bond source may connect components and must be grown normally.
inline std::vector<bool> deferred_onsite(const Prepared &p,
                                         const std::vector<ThermalPrefixTerm> &metadata,
                                         const std::vector<bool> *symbolic) {
    if (std::any_of(p.diagonal_links.begin(), p.diagonal_links.end(), [](bool x) { return x; }))
        return {};
    if (symbolic && symbolic->size() != p.terms.size())
        throw std::invalid_argument("thermal source flags do not match the interaction inventory");
    std::vector<bool> found(p.model->atoms.size()), defer(p.terms.size());
    bool active = false;
    for (std::size_t i = 0; i < p.terms.size(); ++i) {
        const auto &t = p.terms[i];
        if (t.sites.size() != 1 || !(symbolic ? (*symbolic)[i] : metadata[i].source_only))
            continue;
        // Multiple independent source-only terms on a single site could form
        // a connected cluster without any Hamiltonian term.
        const int basis = t.sites.front().basis;
        if (found[basis])
            return {};
        found[basis] = true;
        defer[i] = true;
        active = true;
    }
    if (!active)
        defer.clear();
    return defer;
}
inline bool thermal_extendible(const Prepared &p, const Cluster &c, std::size_t order,
                               const std::vector<ThermalPrefixTerm> &metadata,
                               const ThermalLeafGeometry *leaf_geometry, std::size_t field_order) {
    std::size_t sources = 0;
    for (auto instance : c)
        if (metadata[instance.term].source_only)
            ++sources;
    if (sources > field_order)
        return false;
    auto sites = cluster_sites(p, c);
    std::vector<int> degree(sites.size(), 0);
    std::vector<bool> traceless(sites.size(), false);
    for (auto instance : c) {
        const auto &term = p.terms[instance.term];
        for (std::size_t local = 0; local < term.sites.size(); ++local) {
            auto site = term.sites[local];
            site.cell = site.cell + instance.origin;
            int index = std::lower_bound(sites.begin(), sites.end(), site) - sites.begin();
            ++degree[index];
            traceless[index] = metadata[instance.term].traceless[local];
        }
    }
    std::size_t leaves = 0;
    for (std::size_t i = 0; i < sites.size(); ++i)
        if (degree[i] == 1 && traceless[i])
            ++leaves;
    if (c.size() + (leaves + 1) / 2 > order)
        return false;
    if (!leaf_geometry || c.size() + leaves <= order)
        return true;
    std::vector<Site> exposed;
    exposed.reserve(leaves);
    for (std::size_t i = 0; i < sites.size(); ++i)
        if (degree[i] == 1 && traceless[i])
            exposed.push_back(sites[i]);
    return c.size() + leaf_geometry->minimum_insertions(exposed) <= order;
}
} // namespace glc
