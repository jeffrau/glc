#pragma once
#include "glc/clusters.hpp"
#include "glc/expansions.hpp"
#include "local_symmetry.hpp"
#include <algorithm>
#include <bit>
#include <atomic>
#include <cstdint>
#include <optional>
namespace glc::local_detail {
// Check the quotient multigraph of the translational cover. A tree lifts
// to trees. A unicyclic component does too iff its unique circuit winds by
// a nonzero translation. This proof is conservative for more generators.
inline bool lifted_forest(const CompiledModel &m) {
    struct Edge {
        int target;
        Cell delta;
    };
    using Offset = std::array<std::int64_t, 3>;
    std::vector<std::vector<Edge>> neighbors(m.frames.size());
    for (const auto &op : m.terms) {
        if (op.sites.size() != 2)
            return false;
        auto a = op.sites[0], b = op.sites[1];
        neighbors[a.basis].push_back({b.basis, b.cell - a.cell});
        neighbors[b.basis].push_back({a.basis, a.cell - b.cell});
    }
    std::vector<std::optional<Offset>> potential(m.frames.size());
    for (int i = 0; i < int(m.frames.size()); ++i)
        if (!potential[i]) {
            potential[i] = Offset{};
            std::vector<int> queue{i};
            std::size_t ends = 0;
            bool winds = false;
            for (std::size_t j = 0; j < queue.size(); ++j) {
                int a = queue[j];
                for (auto edge : neighbors[a]) {
                    ++ends;
                    Offset next = *potential[a];
                    for (int k = 0; k < 3; ++k)
                        next[k] += edge.delta[k];
                    auto &v = potential[edge.target];
                    if (!v) {
                        v = next;
                        queue.push_back(edge.target);
                    } else
                        winds |= (*v != next);
                }
            }
            if (ends > 2 * queue.size() || (ends == 2 * queue.size() && !winds))
                return false;
        }
    return true;
}
// Test signed permutations directly in the physical basis, without a
// tolerance. For spin blocks these are simultaneous pi rotations about x
// and z up to a global phase. For general systems they are just two trial
// involutions. A test can fail harmlessly and reduces no support in that case.
inline int character(const Matrix &a, const std::vector<int> &parity, bool reverse) {
    return exact_character(a, [&](int i, int j) {
        return reverse ? a(a.rows() - 1 - i, a.cols() - 1 - j)
                       : Real(parity[i] * parity[j]) * a(i, j);
    });
}
// In a connected vacuum word a cut used exactly once factorizes into
// one-point functions on the two detached fragments. For each product
// require an exact global involution making its endpoint odd and every
// detached term invariant. The nondegenerate ground state has definite
// parity. Thus each cut must occur at least twice, at every order.
inline bool odd_bridge_factors(const CompiledModel &m) {
    for (const auto &op : m.terms)
        if (op.sites.size() != 2)
            return false;
    const auto &sites = m.model.sites;
    std::vector<std::vector<int>> parity;
    for (const auto &s : sites) {
        auto &p = parity.emplace_back(s.dimension(), 1);
        for (int n = 0; n < s.dimension(); ++n) {
            if (s.spins.empty()) {
                p[n] = n % 2 ? -1 : 1;
                continue;
            }
            int digits = n;
            for (const auto &spin : s.spins) {
                int d = spin.twice_spin + 1;
                if (d < 2)
                    return false;
                if ((digits % d) % 2)
                    p[n] *= -1;
                digits /= d;
            }
        }
    }
    const auto &terms = m.model.products;
    std::vector<bool> odd(terms.size());
    for (bool reverse : {false, true}) {
        bool invariant = true;
        for (std::size_t i = 0; i < sites.size(); ++i)
            invariant &= character(sites[i].h0, parity[i], reverse) == 1;
        if (!invariant)
            continue;
        std::vector<int> signs;
        for (const auto &op : terms) {
            if ((op.a == op.b && op.delta == Cell{}) || op.coefficient == Complex{}) {
                signs.push_back(-1);
                continue;
            }
            int l = character(sites[op.a].operators.at(op.left), parity[op.a], reverse);
            int r = character(sites[op.b].operators.at(op.right), parity[op.b], reverse);
            if (!l || l != r) {
                invariant = false;
                break;
            }
            signs.push_back(l);
        }
        if (invariant)
            for (std::size_t j = 0; j < terms.size(); ++j)
                if (signs[j] < 0)
                    odd[j] = true;
    }
    return std::all_of(odd.begin(), odd.end(), [](bool x) { return x; });
}
// Safe even for partial supports. Every degree-one vertex needs a
// second incident operation or an external leg, and adding a bond can
// cover at most two such vertices. A later cycle cannot evade this cost.
inline bool leaves_possible(const Prepared &p, const Cluster &c, std::size_t n, std::size_t legs,
                            std::size_t &discarded, bool cycle_first = false) {
    if (c.size() > n)
        return false;
    std::size_t allowed = legs + 2 * (n - c.size());
    // When every bridge must repeat, a final tree has at most n/2 edges.
    // Every cyclic support has a growth order that starts with a simple
    // cycle. Before closing that cycle its prefixes are paths, so we
    // never need a *branching* tree beyond n/2, even as an intermediate.
    const bool path_or_cycle = cycle_first && !legs && 2 * c.size() > n;
    if (!path_or_cycle && c.size() + 1 <= allowed)
        return true;
    std::array<Site, 64> ends;
    if (c.size() > ends.size() / 2)
        throw std::logic_error("invalid local leaf support");
    std::size_t used = 0;
    for (auto i : c)
        for (auto s : p.terms[i.term].sites) {
            s.cell = s.cell + i.origin;
            ends[used++] = s;
        }
    std::sort(ends.begin(), ends.begin() + used);
    std::size_t vertices = 0, leaves = 0;
    for (std::size_t i = 0; i < used; ++i)
        if (!i || ends[i - 1] != ends[i]) {
            ++vertices;
            leaves += i + 1 == used || ends[i + 1] != ends[i];
        }
    if (leaves > allowed || (path_or_cycle && vertices == c.size() + 1 && leaves > 2)) {
        std::atomic_ref(discarded).fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}
// Each bit identifies a local involution, independently for each basis
// block. A set bit proves the incident interaction preserves this charge
// at this end even when the other end transforms trivially.
using EndpointMasks = std::vector<std::array<std::uint64_t, 2>>;
EndpointMasks endpoint_masks(const CompiledModel &, std::size_t budget);
// Each singly traversed bridge has to separate two external insertions.
// For a ground energy there are none. For a static second derivative the
// two are onsite sources. For one-particle matrix elements they are the
// incoming and outgoing defects. The reference resolvents and complete
// retained-level projectors commute with the detached-side involution.
// A pair of vertices separates at most the diameter of the bridge tree.
// This lower bound is *not* monotone under adding edges. Use only after
// enumeration, since closing a loop can remove several bridges at once.
using MinimumPowers = std::map<HoppingKey, std::size_t>;
inline std::size_t bridge_minimum(const Prepared &p, const Cluster &c, bool two_ends,
                                  MinimumPowers *powers = nullptr,
                                  const EndpointMasks &masks = {}) {
    if (c.size() > 32)
        throw std::logic_error("local bridge mask requires at most 32 edges");
    auto sites = cluster_sites(p, c);
    std::vector<std::vector<std::pair<int, int>>> adj(sites.size());
    std::vector<std::uint64_t> conserved;
    if (!masks.empty())
        conserved.assign(sites.size(), ~std::uint64_t(0));
    for (int i = 0; i < int(c.size()); ++i) {
        auto endpoint = [&](int j) {
            auto s = p.terms[c[i].term].sites[j];
            s.cell = s.cell + c[i].origin;
            return int(std::lower_bound(sites.begin(), sites.end(), s) - sites.begin());
        };
        int a = endpoint(0), b = endpoint(1);
        if (!masks.empty()) {
            const auto &ends = masks.at(c[i].term);
            conserved[a] &= ends[0];
            conserved[b] &= ends[1];
        }
        adj[a].emplace_back(b, i);
        adj[b].emplace_back(a, i);
    }
    std::vector<int> arrival(sites.size(), -1);
    std::vector<std::uint64_t> sides(sites.size());
    int count = 0, clock = 0;
    auto visit = [&](auto &self, int u, int parent) -> int {
        int low = arrival[u] = clock++;
        for (auto [v, id] : adj[u]) {
            if (id == parent)
                continue;
            if (arrival[v] >= 0)
                low = std::min(low, arrival[v]);
            else {
                int down = self(self, v, id);
                low = std::min(low, down);
                if (down > arrival[u]) {
                    auto bit = std::uint64_t(1) << count++;
                    if (two_ends)
                        for (std::size_t k = 0; k < sites.size(); ++k)
                            if (arrival[k] >= arrival[v])
                                sides[k] |= bit;
                }
            }
        }
        return low;
    };
    if (!sites.empty())
        visit(visit, 0, -1);
    int diameter = 0;
    if (two_ends)
        for (std::size_t i = 0; i < sides.size(); ++i)
            for (std::size_t j = 0; j < sides.size(); ++j) {
                // A conserved local charge forbids changing the occupation
                // at either end. Returning to the same vertex remains
                // possible, but saves no bridge traversal.
                bool locked = !conserved.empty() && (conserved[i] || conserved[j]);
                int path = locked ? 0 : std::popcount(sides[i] ^ sides[j]);
                diameter = std::max(diameter, path);
                if (powers) {
                    // Several endpoint pairs can share a translated key.
                    // Keep the least restrictive support in that case.
                    HoppingKey key{sites[i].basis, sites[j].basis, sites[j].cell - sites[i].cell};
                    std::size_t low = c.size() + count - path;
                    auto &x = powers->try_emplace(key, low).first->second;
                    x = std::min(x, low);
                }
            }
    return c.size() + count - diameter;
}
inline std::size_t prune_bridges(std::vector<Cluster> &clusters, const Prepared &p, std::size_t n,
                                 bool two_ends, const EndpointMasks &masks = {},
                                 std::size_t *extra = nullptr) {
    return std::erase_if(clusters, [&](const auto &c) {
        if (c.size() * 2 <= n || bridge_minimum(p, c, two_ends, nullptr, masks) <= n)
            return false;
        if (extra && !masks.empty() && bridge_minimum(p, c, two_ends) <= n)
            ++*extra;
        return true;
    });
}
} // namespace glc::local_detail
