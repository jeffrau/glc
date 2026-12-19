#pragma once
#include "classical_components.hpp"
#include <atomic>
#include <queue>
#include <string_view>
#if __has_include(<boost/unordered/unordered_flat_map.hpp>)
#include <boost/unordered/unordered_flat_map.hpp>
#else
#include <unordered_map>
#endif
#include <boost/multiprecision/cpp_int.hpp>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif

namespace glc::classical::blocks {
using Integer = boost::multiprecision::cpp_int;
struct Factorials {
    std::array<Integer, capacity + 1> values;
    Factorials() {
        values[0] = 1;
        for (int i = 1; i <= capacity; ++i)
            values[i] = values[i - 1] * i;
    }
};

struct Monomial {
    std::vector<int> vertices, bonds;
    // Nonnegative labels below 254 take one byte. Reserve zero for the
    // separator and 255 for a full-width, big-endian label. Unsigned byte
    // order then reproduces the lexicographic order of the two vectors,
    // including prefix keys. The hash never stands in for key equality.
    void pack(std::string &out, bool single) const {
        out.clear();
        auto append = [&](int id) {
            if (id < 254) {
                out.push_back(char(id + 1));
            } else {
                out.push_back(char(255));
                for (int shift = 8 * (sizeof(int) - 1); shift >= 0; shift -= 8)
                    out.push_back(char(id >> shift));
            }
        };
        for (int id : vertices)
            append(id);
        out.push_back(0);
        // With a single distinct exchange factor only its power varies.
        if (single)
            out.push_back(char(bonds.size()));
        else
            for (int id : bonds)
                append(id);
    }

    // Only called on internally generated keys. Zero bytes in an escaped
    // label are part of the label, never separators.
    void unpack(std::string_view code, bool single) {
        auto take = [&]() {
            int byte = static_cast<unsigned char>(code.front());
            code.remove_prefix(1);
            return byte;
        };
        auto read = [&]() {
            int id = take();
            if (id != 255)
                return id - 1;
            id = 0;
            for (std::size_t i = 0; i < sizeof(int); ++i)
                id = (id << 8) | take();
            return id;
        };
        vertices.clear();
        while (code.front() != 0)
            vertices.push_back(read());
        code.remove_prefix(1);
        if (single) {
            bonds.assign(take(), 0);
        } else {
            bonds.clear();
            while (!code.empty())
                bonds.push_back(read());
        }
    }
};

// Sum free embeddings before doing any series arithmetic. Monomials with
// v vertices and k lines share denominator v! k! even for a heterogeneous
// unit cell. This both avoids floating reduction error and allows exact,
// order-independent parallel accumulation.
struct Polynomial {
    using Term = std::pair<std::string, Integer>;
    std::vector<Term> terms;
    std::size_t assignments = 0, decorations = 0;
    bool single = false;
};

// Each graph permutation also permutes simple edges, possibly reversing
// their direction in the fixed edge list. The group acts on the whole
// placement (basis labels and directed matrices) and its line counts.
struct BlockAction {
    Canonical::Permutation vertex;
    std::array<unsigned char, capacity> edge{};
    Mask flipped = 0;
};

inline std::vector<BlockAction> block_actions(const Shape &g, Count aut, const Lines &edges,
                                              Space &space) {
    // Listing a factorial number of permutations can overwhelm the
    // component sum. Use ordinary enumeration for such blocks, or when
    // the worker cannot spare this temporary storage. Never use a
    // truncated list as a group.
    constexpr Count max_actions = 128;
    constexpr auto bytes = sizeof(BlockAction) + sizeof(Canonical::Permutation);
    if (aut <= 1 || aut > max_actions || aut > (space.limit - space.used) / bytes)
        return {};
    space.check(aut, bytes, "block permutations");
    std::vector<Canonical::Permutation> permutations;
    permutations.reserve(aut);
    Canonical search(g, &permutations);
    require(permutations.size() == aut, "incomplete block automorphisms");
    int index[capacity][capacity];
    for (int j = 0; j < int(edges.size()); ++j) {
        auto [x, y] = edges[j];
        index[x][y] = index[y][x] = j;
    }
    std::vector<BlockAction> group;
    group.reserve(aut);
    for (auto &perm : permutations) {
        BlockAction action{perm};
        for (int j = 0; j < int(edges.size()); ++j) {
            auto [x, y] = edges[j];
            int a = perm[x], b = perm[y];
            action.edge[j] = index[a][b];
            if (a < b)
                action.flipped |= bit(j);
        }
        group.push_back(action);
    }
    return group;
}

// Every relabelled placement has the same embedding count: translate
// the new anchor back to the reference cell. Line multinomials and the
// full Cartesian sum are also invariant. Keep the lexicographically
// first word and multiply it by |G| / |stabilizer of the whole word|.
inline int decoration_orbit(const std::vector<BlockAction> &group, const Components &axes,
                            bool uniform, int v, int e, const int *sites, const int *types,
                            const int *copies) {
    if (group.empty())
        return 1;
    auto compare = [&](const BlockAction &a) {
        if (!uniform) {
            for (int i = 0; i < v; ++i)
                if (int diff = sites[a.vertex[i]] - sites[i])
                    return diff;
            for (int j = 0; j < e; ++j) {
                int t = types[a.edge[j]];
                if (a.flipped & bit(j))
                    t = axes.reversed[t];
                if (t != types[j])
                    return t - types[j];
            }
        }
        for (int j = 0; j < e; ++j)
            if (int diff = copies[a.edge[j]] - copies[j])
                return diff;
        return 0;
    };
    int fixed = 0;
    for (auto &action : group) {
        int cmp = compare(action);
        if (cmp < 0)
            return 0;
        fixed += cmp == 0;
    }
    return int(group.size()) / fixed;
}

struct Accumulator {
#if __has_include(<boost/unordered/unordered_flat_map.hpp>)
    using Table = boost::unordered_flat_map<std::string, Integer>;
    static constexpr auto backend = "boost_flat";
#else
    using Table = std::unordered_map<std::string, Integer>;
    static constexpr auto backend = "std_unordered";
#endif
    // All contributions of a given simple graph use the same number of
    // vertices. Keep those lookups together and bound the size of a rehash.
    std::array<Table, capacity + 1> tables;
    std::string buffer;
    Polynomial result;
    Space scratch;
    Accumulator(std::size_t limit, bool single) : scratch{limit} {
        result.single = single;
    }

    Integer &coefficient(const Monomial &key) {
        key.pack(buffer, result.single);
        auto [it, added] = tables[key.vertices.size()].try_emplace(buffer);
        if (added)
            // Allow for rehashing, integer limbs and the sorted runs.
            scratch.keep(1, 384 + 2 * buffer.size(), "block polynomial");
        return it->second;
    }

    void order() {
        auto &run = result.terms;
        std::size_t size = 0;
        for (const auto &table : tables)
            size += table.size();
        run.reserve(size);
        for (auto &table : tables) {
            for (auto &[key, value] : table)
                run.emplace_back(key, std::move(value));
            Table{}.swap(table);
        }
        // Descending runs let the merge consume entries from the back.
        std::sort(run.begin(), run.end(),
                  [](const auto &a, const auto &b) { return a.first > b.first; });
    }

    // Distribute the copies of a bond among its nonzero component
    // pairs. Visit only sorted assignments. If r copies are assigned so
    // far and the last pair now occurs c times, multiply by r/c. This
    // supplies the multinomial for indistinguishable parallel lines.
    void decorate(const Components &axes, const Lines &edges, const int *sites, const int *types,
                  const int *copies, int v, int k, int p, const Integer &weight) {
        std::array<int, capacity> slot{}, last{};
        for (int i = 0; i < v; ++i)
            slot[i] = axes.roots[sites[i]];
        for (int j = 0; j < int(edges.size()); ++j) {
            auto [x, y] = edges[j];
            last[x] = last[y] = j;
        }
        Monomial key;
        key.vertices.resize(v);
        key.bonds.resize(k);
        std::array<int, capacity> labels{};
        auto visit = [&](auto &&self, int j, int r, int first, int same, int depth, int cost,
                         const Integer &mult) -> void {
            if (depth == k) {
                std::copy_n(slot.begin(), v, key.vertices.begin());
                std::sort(key.vertices.begin(), key.vertices.end());
                if (!result.single) {
                    std::copy_n(labels.begin(), k, key.bonds.begin());
                    std::sort(key.bonds.begin(), key.bonds.end());
                }
                coefficient(key) += mult;
                return;
            }
            auto [x, y] = edges[j];
            const auto &entries = axes.matrices[types[j]];
            int a = slot[x], b = slot[y];
            for (int l = first; l < int(entries.size()); ++l) {
                auto [i, h, factor] = entries[l];
                slot[x] = axes.vertices[a].raise[i];
                slot[y] = axes.vertices[b].raise[h];
                labels[depth] = factor;
                int count = l == first ? same + 1 : 1;
                int next = cost;
                bool done = r + 1 == copies[j];
                // At beta=0 each local measure is invariant under the
                // reflection of ANY coordinate. A finished vertex with
                // an odd component therefore costs at least one power.
                if (done) {
                    if ((last[x] == j && axes.vertices[slot[x]].forbidden) ||
                        (last[y] == j && axes.vertices[slot[y]].forbidden))
                        continue;
                    next += last[x] == j && axes.vertices[slot[x]].odd_component;
                    next += last[y] == j && axes.vertices[slot[y]].odd_component;
                }
                if (next > p)
                    continue;
                auto descend = [&](const Integer &value) {
                    if (done)
                        self(self, j + 1, 0, 0, 0, depth + 1, next, value);
                    else
                        self(self, j, r + 1, l, count, depth + 1, next, value);
                };
                if (count == r + 1)
                    descend(mult);
                else
                    descend(mult * (r + 1) / count);
            }
            slot[x] = a;
            slot[y] = b;
        };
        visit(visit, 0, 0, 0, 0, 0, k, weight);
    }

    void expand(const Shape &g, Count aut, const Geometry &geo, const Walks &walks,
                const Factorials &fact, int p, int sources, const Components *axes) {
        const auto edges = lines(g);
        const int e = int(edges.size());
        const int max_odd = geo.field ? p : sources;
        // At the minimum possible order every odd vertex must be
        // paired by repeating an existing line. If even one is isolated
        // among odd vertices, no term can survive. This filter is local
        // to evaluation, never to further graph growth.
        const auto odd_vertices = g.odd();
        if (e + std::popcount(odd_vertices) / 2 == p)
            for (Mask s = odd_vertices; s; s &= s - 1)
                if (!(g.adj[first(s)] & odd_vertices))
                    return;
        const Integer orbits = fact.values[g.n] / aut;
        std::array<int, capacity> degrees{}, copies{};
        for (int v = 0; v < g.n; ++v)
            degrees[v] = std::popcount(g.adj[v]);
        copies.fill(1);
        // A vertex with no remaining incident edge needs at least one
        // external leg or a field. Each extra line can otherwise repair
        // two odd endpoints. The bound is independent of the embedding.
        std::array<Mask, capacity + 1> available{};
        for (int i = e - 1; i >= 0; --i)
            available[i] = available[i + 1] | bit(edges[i].first) | bit(edges[i].second);
        Monomial key;
        key.vertices.resize(g.n);
        key.bonds.reserve(p);

        const auto group = block_actions(g, axes ? aut : 1, edges, scratch);
        const auto bytes = group.size() * sizeof(BlockAction);
        scratch.keep(1, bytes, "block actions");
        auto record = [&](const auto &sites, const auto &types, Count ways) {
            if (!ways)
                return;
            const Integer weight = orbits * ways;
            // Loop over every assignment to the labelled edges of the
            // simple block. The common divisor is then the simple graph's
            // automorphism order, including when parallel copies break it.
            auto visit = [&](auto &&self, int start, int k, Mask odd,
                             const Integer &factor) -> void {
                int o = std::popcount(odd);
                if (k + o <= p && o <= max_odd) {
                    if (axes) {
                        const int orbit =
                            decoration_orbit(group, *axes, geo.uniform(), g.n, e, sites.data(),
                                             types.data(), copies.data());
                        if (orbit) {
                            ++result.decorations;
                            decorate(*axes, edges, sites.data(), types.data(), copies.data(), g.n,
                                     k, p, weight * factor * orbit);
                        }
                    } else {
                        for (int i = 0; i < g.n; ++i)
                            key.vertices[i] = sites[i] * (p + 1) + degrees[i];
                        std::sort(key.vertices.begin(), key.vertices.end());
                        key.bonds.clear();
                        for (int i = 0; i < e; ++i)
                            key.bonds.insert(key.bonds.end(), copies[i], types[i]);
                        if (!geo.uniform())
                            std::sort(key.bonds.begin(), key.bonds.end());
                        coefficient(key) += weight * factor;
                    }
                    ++result.assignments;
                }
                if (k == p)
                    return;
                for (int i = start; i < e; ++i) {
                    auto [a, b] = edges[i];
                    auto after = odd ^ bit(a) ^ bit(b);
                    int forced = std::popcount(after & ~available[i]);
                    if (forced > max_odd || k + 1 + (std::popcount(after) + forced + 1) / 2 > p)
                        continue;
                    ++degrees[a];
                    ++degrees[b];
                    ++copies[i];
                    // Update the multinomial k! / product(m_i!).
                    Integer next = factor * (k + 1) / copies[i];
                    self(self, i, k + 1, after, next);
                    --copies[i];
                    --degrees[b];
                    --degrees[a];
                }
            };
            visit(visit, 0, e, g.odd(), fact.values[e]);
        };
        if (geo.uniform()) {
            const std::array<int, capacity> zero{};
            record(zero, zero, walks.count(g));
        } else if (!axes) {
            weighted(geo, g, edges, record);
        } else {
            // Many placements can have the same list of oriented tensor
            // labels. Sum their counts before contracting components.
            auto used = scratch.used;
            std::map<std::vector<int>, Count> counts;
            weighted(geo, g, edges, [&](const auto &sites, const auto &types, Count ways) {
                std::vector<int> labels(sites.begin(), sites.begin() + g.n);
                labels.insert(labels.end(), types.begin(), types.begin() + e);
                auto [it, fresh] = counts.try_emplace(labels);
                if (fresh)
                    scratch.keep(1, 128 + labels.size() * sizeof(int), "tensor placements");
                increment(it->second, ways);
            });
            const auto temp = scratch.used - used;
            for (const auto &[labels, ways] : counts) {
                std::array<int, capacity> sites{}, types{};
                std::copy_n(labels.begin(), g.n, sites.begin());
                std::copy_n(labels.begin() + g.n, e, types.begin());
                record(sites, types, ways);
            }
            scratch.used -= temp;
        }
        scratch.used -= bytes;
    }
};

// Restore a single deterministic order before any floating arithmetic.
// Every worker has already combined its own duplicates and sorted its
// run. The heap holds only one cursor per nonempty run.
inline Polynomial merge(std::vector<Accumulator> &parts) {
    Polynomial out;
    out.single = parts.front().result.single;
    auto later = [&](int a, int b) {
        return parts[a].result.terms.back().first > parts[b].result.terms.back().first;
    };
    std::priority_queue<int, std::vector<int>, decltype(later)> heap(later);
    std::size_t total = 0;
    for (int i = 0; i < int(parts.size()); ++i) {
        const auto &part = parts[i].result;
        total += part.terms.size();
        out.assignments += part.assignments;
        out.decorations += part.decorations;
        if (!part.terms.empty())
            heap.push(i);
    }
    if (heap.size() == 1) {
        out.terms = std::move(parts[heap.top()].result.terms);
        std::reverse(out.terms.begin(), out.terms.end());
        return out;
    }
    out.terms.reserve(total);
    while (!heap.empty()) {
        int i = heap.top();
        heap.pop();
        auto &run = parts[i].result.terms;
        auto &term = run.back();
        if (!out.terms.empty() && out.terms.back().first == term.first)
            out.terms.back().second += term.second;
        else
            out.terms.push_back(std::move(term));
        run.pop_back();
        if (!run.empty())
            heap.push(i);
    }
    return out;
}

template <class T>
inline Polynomial compile(const Catalogue &catalogue, const Geometry &geo, const Walks &walks,
                          const Factorials &fact, const Settings &cfg, Space &support,
                          const VectorLayout<T> *axes) {
    if (!catalogue.count)
        return {};
    const int p = cfg.order;
    const int sources = cfg.probes.empty() ? 0 : cfg.degree;
    const int workers = std::min<std::size_t>(cfg.limits.threads, catalogue.count);
    support.keep(catalogue.count, sizeof(Level::value_type *), "block schedule");
    std::vector<const Level::value_type *> jobs;
    jobs.reserve(catalogue.count);
    for (const auto &level : catalogue.levels)
        for (auto &item : level)
            jobs.push_back(&item);
    support.keep(workers, sizeof(Accumulator), "polynomial workers");
    const bool single = axes ? axes->factors.size() == 1 : geo.edge_types.size() == 1;
    std::vector<Accumulator> partial;
    partial.reserve(workers);
    for (int i = 0; i < workers; ++i)
        partial.emplace_back((support.limit - support.used) / workers, single);
    std::exception_ptr failure;
    std::atomic<bool> failed{false};
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for num_threads(workers) schedule(dynamic, 4)
#endif
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        if (failed.load(std::memory_order_relaxed))
            continue;
        try {
            int id = 0;
#ifdef GLC_HAVE_OPENMP
            id = omp_get_thread_num();
#endif
            auto &[g, aut] = *jobs[j];
            partial[id].expand(g, aut, geo, walks, fact, p, sources, axes);
        } catch (...) {
            if (!failed.exchange(true))
                failure = std::current_exception();
        }
    }
    if (failure)
        std::rethrow_exception(failure);
    for (auto &part : partial)
        support.keep(1, part.scratch.peak, "block polynomials");
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for num_threads(workers)
#endif
    for (int i = 0; i < workers; ++i) {
        try {
            partial[i].order();
        } catch (...) {
            if (!failed.exchange(true))
                failure = std::current_exception();
        }
    }
    if (failure)
        std::rethrow_exception(failure);
    return merge(partial);
}
} // namespace glc::classical::blocks
