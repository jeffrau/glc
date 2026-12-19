#pragma once
#include "classical_series.hpp"
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <limits>
#include <mutex>

// The vertices of a diagram are cumulants. Unlike physical cluster sites,
// nonadjacent vertices can be placed at the same site.
namespace glc::classical::blocks {
using Mask = std::uint32_t;
constexpr int capacity = std::numeric_limits<Mask>::digits;
inline Mask bit(int i) {
    return Mask{1} << i;
}
inline int first(Mask x) {
    return std::countr_zero(x);
}
inline Mask below(int n) {
    return n == capacity ? ~Mask{0} : bit(n) - 1;
}

struct Shape {
    int n = 0;
    std::array<Mask, capacity> adj{};
    auto operator<=>(const Shape &) const = default;
    void join(int x, int y) {
        adj[x] |= bit(y);
        adj[y] |= bit(x);
    }
    void ear(int x, int y, int length) {
        for (int i = 1; i < length; ++i) {
            join(x, n);
            x = n++;
        }
        join(x, y);
    }
    Mask odd() const {
        Mask m = 0;
        for (int i = 0; i < n; ++i)
            if (std::popcount(adj[i]) & 1)
                m |= bit(i);
        return m;
    }
    // Only called for graphs already known to be connected and bipartite.
    Mask side() const {
        Mask left = 1, seen = 1, level = 1;
        bool add = false;
        while (level) {
            Mask next = 0;
            for (; level; level &= level - 1)
                next |= adj[first(level)];
            level = next & ~seen;
            seen |= level;
            if (add)
                left |= level;
            add = !add;
        }
        return left;
    }
};

using Count = std::uint64_t;
inline Count product(Count a, Count b) {
    if (a && b > std::numeric_limits<Count>::max() / a)
        throw std::overflow_error("classical diagram count overflow");
    return a * b;
}
inline void increment(Count &a, Count b) {
    if (b > std::numeric_limits<Count>::max() - a)
        throw std::overflow_error("classical embedding count overflow");
    a += b;
}

// Ordered equitable partition refinement. The number of labelings with
// the same canonical adjacency is the order of the automorphism group.
// Equivalent twins can be searched once only if their multiplicity is kept.
struct Canonical {
    struct Partition {
        std::array<Mask, capacity> cells{};
        int n = 0;
    };
    using Permutation = std::array<int, capacity>;
    const Shape &g;
    std::vector<Permutation> *actions;
    Shape best;
    Count aut = 0;
    void search(Partition p, Count weight) {
        for (int h = 0; h < p.n && p.n < g.n;) {
            Mask splitter = p.cells[h++];
            bool changed = false;
            Partition q;
            for (int j = 0; j < p.n; ++j) {
                Mask s = p.cells[j];
                if (std::has_single_bit(s)) {
                    q.cells[q.n++] = s;
                    continue;
                }
                std::array<Mask, capacity> bins{};
                Mask used = 0;
                for (; s; s &= s - 1) {
                    int v = first(s), k = std::popcount(g.adj[v] & splitter);
                    bins[k] |= bit(v);
                    used |= bit(k);
                }
                changed |= !std::has_single_bit(used);
                for (; used; used &= used - 1)
                    q.cells[q.n++] = bins[first(used)];
            }
            if (changed) {
                p = q;
                h = 0;
            }
        }
        if (p.n == g.n) {
            Shape key;
            key.n = g.n;
            Permutation perm{};
            for (int i = 0; i < g.n; ++i)
                perm[first(p.cells[i])] = i;
            for (int i = 0; i < g.n; ++i)
                for (Mask s = g.adj[i]; s; s &= s - 1)
                    key.adj[perm[i]] |= bit(perm[first(s)]);
            // The optional second pass starts from a canonical graph.
            // Every labelling reproducing it is an actual automorphism.
            if (actions && key == g)
                actions->push_back(perm);
            if (!aut || key < best) {
                best = key;
                aut = weight;
            } else if (key == best)
                increment(aut, weight);
            return;
        }
        int at = -1;
        for (int i = 0; i < p.n; ++i)
            if (!std::has_single_bit(p.cells[i]) &&
                (at < 0 || std::popcount(p.cells[i]) < std::popcount(p.cells[at])))
                at = i;
        Mask s = p.cells[at];
        for (int i = p.n++; i > at; --i)
            p.cells[i] = p.cells[i - 1];
        for (Mask todo = s; todo;) {
            int i = first(todo);
            Mask twins = bit(i);
            // The counting pass can fold twins. Listing permutations
            // needs each distinct choice, including the twin swaps.
            for (Mask other = todo & (todo - 1); !actions && other; other &= other - 1) {
                int j = first(other);
                if (!((g.adj[i] ^ g.adj[j]) & ~(bit(i) | bit(j))))
                    twins |= bit(j);
            }
            todo &= ~twins;
            p.cells[at] = bit(i);
            p.cells[at + 1] = s ^ bit(i);
            search(p, product(weight, std::popcount(twins)));
        }
    }
    explicit Canonical(const Shape &shape, std::vector<Permutation> *group = nullptr)
        : g(shape), actions(group) {
        Partition p;
        p.cells[p.n++] = below(g.n);
        search(p, 1);
    }
};

using Level = std::map<Shape, Count>;

// Every simple biconnected graph can be built by adding open ears to
// a cycle. Each ear adds >=1 line and changes parity at just two old
// vertices. Thus e + odd/2 cannot decrease, even during generation.
// Parallel copies are assigned separately after generation.
struct Catalogue {
    // A layer is immutable before any worker reads it. Only larger
    // layers receive insertions, partitioned by canonical adjacency.
    int shards;
    std::vector<Level> levels;
    std::vector<std::size_t> histogram;
    std::size_t count = 0;
    Catalogue(int p, bool bipartite, std::size_t limit, Space &space, Progress progress,
              int threads)
        : shards(p >= 13 && threads > 1 ? 128 : 1), levels((p + 1) * shards), histogram(p) {
        require(p <= capacity, "classical diagram order exceeds mask width");
        // At e + odd/2 = p every added line would have to pair
        // two odd endpoints, leaving all degrees even. Then the line
        // count is even on a bipartite graph (sum one side's degrees).
        // This saves a whole generation at odd orders, even with fields.
        if (bipartite && (p & 1))
            --p;
        if (!p)
            return;
        space.keep(levels.size(), sizeof(Level), "block levels");
        std::vector<std::mutex> locks(shards);
        std::atomic<std::size_t> size{0};
        std::atomic<bool> failed{false};
        std::exception_ptr failure;
        constexpr std::size_t bytes = sizeof(Shape) + 96;
        const std::size_t budget = (space.limit - space.used) / bytes;
        auto insert = [&](int e, const Shape &g) {
            Canonical canonical(g);
            unsigned key = 0;
            for (int i = 0; i < g.n; ++i)
                key = (key ^ canonical.best.adj[i]) * 16777619u;
            int index = (key ^ (key >> 16)) % shards;
            std::lock_guard guard(locks[index]);
            auto &table = levels[e * shards + index];
            if (table.contains(canonical.best))
                return;
            const auto current = size.fetch_add(1, std::memory_order_relaxed);
            require(current < limit, "renormalized blocks exceed max_clusters");
            require(current < budget, "simple blocks exceeds workspace budget");
            table.emplace(canonical.best, canonical.aut);
        };
        Shape edge;
        edge.n = 2;
        edge.join(0, 1);
        insert(1, edge);
        histogram[0] = 1;
        if (progress)
            progress(1, 1);
        for (int e = 3; e <= p; ++e) {
            if (!bipartite || !(e & 1)) {
                Shape cycle;
                cycle.n = 1;
                cycle.ear(0, 0, e);
                insert(e, cycle);
            }
            for (int j = 0; j < shards; ++j)
                histogram[e - 1] += levels[e * shards + j].size();
            if (progress)
                progress(e, histogram[e - 1]);
            if (e == p)
                break;
            auto grow = [&](const Shape &g) {
                const Mask left = bipartite ? g.side() : 0, odd = g.odd();
                for (int i = 0; i < g.n; ++i)
                    for (int j = 0; j < i; ++j) {
                        int min = (g.adj[i] & bit(j)) ? 2 : 1;
                        if (bipartite &&
                            ((min & 1) != int(bool(left & bit(i)) != bool(left & bit(j)))))
                            ++min;
                        int max = p - e - std::popcount(odd ^ bit(i) ^ bit(j)) / 2;
                        for (int len = min; len <= max; len += bipartite ? 2 : 1) {
                            Shape child = g;
                            child.ear(i, j, len);
                            insert(e + len, child);
                        }
                    }
            };
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for num_threads(threads)                                                      \
    schedule(dynamic, 1) if (shards > 1 && histogram[e - 1] >= 128)
#endif
            for (int j = 0; j < shards; ++j) {
                try {
                    for (const auto &[g, aut] : levels[e * shards + j]) {
                        if (failed.load(std::memory_order_relaxed))
                            break;
                        grow(g);
                    }
                } catch (...) {
                    if (!failed.exchange(true))
                        failure = std::current_exception();
                }
            }
            if (failure)
                std::rethrow_exception(failure);
        }
        count = size.load();
        space.keep(count, bytes, "simple blocks");
    }
};
} // namespace glc::classical::blocks
