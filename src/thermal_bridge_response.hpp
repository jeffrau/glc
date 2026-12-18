#pragma once
#include "glc/clusters.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace glc::thermal_detail {
// Each vertex carries a nonzero probe Q_i = c_i S_i^a. A simultaneous pi
// rotation about these local axes must leave each bond invariant. Hence an
// insertion perpendicular to the axis has zero response to Q on either
// side of a cut. The caller verifies this and supplies -J_ab/(c_a c_b).
template <class T> struct BridgeResponses {
    std::vector<T> factors;
    std::vector<int> marker;

    BridgeResponses() = default;
    BridgeResponses(const Prepared &p, std::vector<T> f)
        : factors(std::move(f)), marker(p.model->atoms.size(), -1) {
        for (std::size_t i = 0; i < p.terms.size(); ++i) {
            const auto &sites = p.terms[i].sites;
            if (sites.size() == 1)
                marker[sites.front().basis] = int(i);
        }
        if (std::find(marker.begin(), marker.end(), -1) != marker.end())
            factors.clear();
    }

    using Row = std::vector<T>;
    template <class Lookup>
    std::optional<Row> reduce(const Prepared &p, const Cluster &c, std::size_t order,
                              Lookup lookup) const {
        if (factors.empty() || c.size() < 3 || c.size() > order)
            return {};
        std::vector<Site> ends;
        for (auto &i : c) {
            auto &term = p.terms[i.term];
            if (term.sites.size() == 1)
                ends.push_back({term.sites[0].cell + i.origin, term.sites[0].basis});
        }
        if (ends.size() != 2)
            return {};

        // The shores containing the first source are nested for all bridges
        // separating the two sources. Other bridges must occur at least twice
        // by time reversal in the unmarked component.
        using Mask = std::uint64_t;
        const auto sites = cluster_sites(p, c);
        if (sites.size() >= 64)
            return {};
        auto bit = [&](Site s) {
            return Mask(1) << (std::lower_bound(sites.begin(), sites.end(), s) - sites.begin());
        };
        struct Edge {
            Instance instance;
            Mask both;
        };
        std::vector<Edge> edges;
        for (auto &i : c) {
            auto &term = p.terms[i.term];
            if (term.sites.size() == 2) {
                Mask both = 0;
                for (auto site : term.sites)
                    both |= bit({site.cell + i.origin, site.basis});
                edges.push_back({i, both});
            }
        }
        const Mask all = (Mask(1) << sites.size()) - 1;
        struct Cut {
            Mask left;
            Site before, after;
            int bond;
        };
        std::size_t minimum = c.size();
        std::vector<Cut> cuts;
        for (auto &e : edges) {
            Mask left = bit(ends[0]), old;
            do {
                old = left;
                for (auto &f : edges)
                    if (&e != &f && (left & f.both))
                        left |= f.both;
            } while (old != left);
            if (left == all)
                continue;
            if (left & bit(ends[1])) {
                ++minimum;
                continue;
            }
            cuts.push_back({left, sites[std::countr_zero(left & e.both)],
                            sites[std::countr_zero(~left & e.both)],
                            p.terms[e.instance.term].model_bond});
        }
        if (minimum > order || minimum + cuts.size() <= order)
            return {};
        std::sort(cuts.begin(), cuts.end(), [](auto &a, auto &b) { return a.left < b.left; });
        // At least one of these cuts occurs exactly once in every retained
        // monomial. Taking more cuts only increases cancellation and work.
        cuts.resize(order - minimum + 1);
        const auto m = cuts.size();
        auto segment = [&](std::size_t first, std::size_t last) -> Row {
            Mask region = (last == m ? all : cuts[last].left) &
                          ~(first == 0 ? Mask(0) : cuts[first - 1].left);
            auto a = first == 0 ? ends[0] : cuts[first - 1].after;
            auto b = last == m ? ends[1] : cuts[last].before;
            Cluster sub;
            for (auto &e : edges)
                if ((region & e.both) == e.both)
                    sub.push_back(e.instance);
            sub.push_back({marker[a.basis], a.cell});
            if (a != b)
                sub.push_back({marker[b.basis], b.cell});
            // Distinct marked vertices already give the mixed derivative.
            // A repeated vertex has a single Taylor coefficient of s^2.
            Row result = lookup(std::move(sub));
            if (a == b)
                for (auto &v : result)
                    v *= 2;
            return result;
        };

        // A single use of bridge i gives -J/beta times the product of
        // the reduced endpoint derivatives. Compute the union by first cut:
        // prefix[j] excludes every earlier single use, including overlaps.
        std::vector<Row> prefix;
        for (std::size_t j = 0; j <= m; ++j) {
            Row value = j == m ? Row(order + 1) : segment(0, j);
            for (std::size_t i = 0; i < j; ++i) {
                Row suffix = segment(i + 1, j);
                const T &factor = factors[cuts[i].bond];
                for (std::size_t k = 2; k < order; ++k) {
                    if (prefix[i][k] == 0)
                        continue;
                    T x = factor * prefix[i][k];
                    if (j != m)
                        x = -x;
                    for (std::size_t l = 2; k + l <= order + 1; ++l)
                        if (suffix[l] != 0)
                            value[k + l - 1] += x * suffix[l];
                }
            }
            if (j == m)
                return value;
            prefix.push_back(std::move(value));
        }
        return {};
    }
};
} // namespace glc::thermal_detail
