#pragma once
#include "classical_model.hpp"
#include "colored_graph.hpp"
#include <exception>
#include <numeric>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif

namespace glc::classical {

// Growth publishes a lexicographically sorted range for each support size.
// Search that immutable inventory directly, without copying all its keys into
// a second tree. Every occurrence of a child still contributes separately.
struct Groups {
    const std::vector<Cluster> &clusters;
    std::vector<std::size_t> offsets, owner, reps, multiplicity;
    std::size_t hits = 0, reused = 0, cache_bytes = 0;
    int workers = 1;

    std::size_t locate(const Cluster &c, bool required = true) const {
        auto first = clusters.begin() + offsets[c.size()];
        auto last = clusters.begin() + offsets[c.size() + 1];
        auto it = std::lower_bound(first, last, c);
        if (it == last || *it != c) {
            if (required)
                throw std::logic_error("missing classical support");
            return SIZE_MAX;
        }
        return it - clusters.begin();
    }

    struct Pending {
        GraphKey key;
        std::size_t earlier = SIZE_MAX;
        std::exception_ptr error;
    };

    template <class Colors>
    Groups(const std::vector<Cluster> &inventory, int depth, const Colors &colors,
           const Limits &limits, Space &support, bool marked, const SymmetryInfo *orbits)
        : clusters(inventory), offsets(depth + 2), owner(clusters.size()) {
        for (const auto &c : clusters)
            ++offsets[c.size() + 1];
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        const auto &m = colors.m;
        const auto &ops = m.group.operations;
        if (orbits && !marked)
            multiplicity.resize(clusters.size());
        const bool graphs = limits.thermal_graphs && limits.kernel_cache_bytes;
        std::map<GraphKey, std::size_t> cache;
        auto prepare = [&](std::size_t i, Pending &p) {
            const auto &c = clusters[i];
            if (!orbits) {
                // Explicitly supplied maps need not form a group. Reuse only
                // a verified earlier image, just as in serial classification.
                for (std::size_t k = 1; k < ops.size(); ++k) {
                    auto image = canonicalize(m.geo, transform_cluster(ops[k], c)).terms;
                    if (image < c) {
                        p.earlier = locate(image, false);
                        if (p.earlier != SIZE_MAX)
                            return;
                    }
                }
            } else if (!marked) {
                // Only the orbit size is needed for a scalar. Count maps that
                // fix this support modulo translations, including identity.
                std::size_t stabilizer = 1;
                for (std::size_t k = 1; k < ops.size(); ++k)
                    stabilizer += canonicalize(m.geo, transform_cluster(ops[k], c)).terms == c;
                if (ops.size() % stabilizer)
                    throw std::logic_error("invalid classical support stabilizer");
                multiplicity[i] = ops.size() / stabilizer;
            }
            if (graphs)
                p.key = colors.key(c);
        };
        auto publish = [&](std::size_t i, Pending &p) {
            if (p.error)
                std::rethrow_exception(p.error);
            auto &rep = owner[i];
            if (p.earlier != SIZE_MAX) {
                rep = owner[p.earlier];
                ++reused;
                return;
            }
            rep = reps.size();
            if (graphs) {
                auto it = cache.find(p.key);
                if (it != cache.end()) {
                    rep = it->second;
                    ++hits;
                    return;
                }
                auto bytes = 128 + p.key.size() * sizeof(int);
                if (bytes <= limits.kernel_cache_bytes - cache_bytes &&
                    bytes <= support.limit - support.used) {
                    support.keep(1, bytes, "graph cache");
                    cache_bytes += bytes;
                    // Copy only the used entries, as charged above.
                    cache.emplace(p.key, rep);
                }
            }
            reps.push_back(i);
        };

        // One key contains the vertex colors and upper triangle for at most
        // depth+1 physical vertices plus two insertion vertices. Bound the
        // pending keys independently of total inventory size. A tight budget
        // falls back to the original one-at-a-time path.
        std::size_t batch = 1;
#ifdef GLC_HAVE_OPENMP
        if (limits.thermal_parallel_prepare && limits.threads > 1 && (graphs || ops.size() > 1))
            batch = 256 * limits.threads;
#endif
        const std::size_t vertices = depth + 3;
        const auto bytes = sizeof(Pending) + 128 + sizeof(int) * (2 + vertices * (vertices + 1));
        for (std::size_t begin = 0; begin < clusters.size();) {
            auto n =
                std::min({batch, clusters.size() - begin, (support.limit - support.used) / bytes});
            if (n < 64) {
                Pending p;
                prepare(begin, p);
                publish(begin++, p);
                continue;
            }
            support.check(n, bytes, "parallel graph keys");
            std::vector<Pending> pending(n);
#ifdef GLC_HAVE_OPENMP
            const auto threads = std::min<std::size_t>(limits.threads, (n + 15) / 16);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
#endif
            for (std::size_t j = 0; j < n; ++j) {
#ifdef GLC_HAVE_OPENMP
                if (j == 0)
                    workers = std::max(workers, omp_get_num_threads());
#endif
                try {
                    prepare(begin + j, pending[j]);
                } catch (...) {
                    pending[j].error = std::current_exception();
                }
            }
            // Cache admission and representative choice follow serial order
            // even if a key is duplicated in the batch or the cache fills.
            for (std::size_t j = 0; j < n; ++j) {
                publish(begin + j, pending[j]);
                pending[j].key = GraphKey{};
            }
            begin += n;
        }
    }
};

} // namespace glc::classical
