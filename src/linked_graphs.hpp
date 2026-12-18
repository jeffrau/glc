#pragma once
#include "colored_graph.hpp"
#include "glc/clusters.hpp"
#include <bit>
#include <exception>
#include <limits>
namespace glc {
inline Graph induced_graph(const Model &model, const std::vector<Site> &sites,
                           const std::vector<int> &vertices_, const std::vector<int> &forward_,
                           const std::vector<int> &reverse_) {
    if (sites.size() >= std::numeric_limits<unsigned>::digits)
        throw std::length_error("induced graph exceeds site mask width");
    int n = sites.size();
    Graph g{{}, std::vector<std::vector<int>>(n, std::vector<int>(n)), std::vector<unsigned>(n)};
    for (auto s : sites)
        g.vertices.push_back(vertices_[s.basis]);
    for (int i = 0; i < n; ++i)
        for (std::size_t b = 0; b < model.bonds.size(); ++b) {
            const auto &bond = model.bonds[b];
            if (sites[i].basis != bond.a)
                continue;
            Site other{sites[i].cell + bond.displacement, bond.b};
            auto at = std::lower_bound(sites.begin(), sites.end(), other);
            if (at == sites.end() || *at != other)
                continue;
            int j = at - sites.begin();
            if (g.edges[i][j] != 0)
                throw std::logic_error("multiple graph edges");
            g.edges[i][j] = forward_[b];
            g.edges[j][i] = reverse_[b];
            if (forward_[b]) {
                g.adjacency[i] |= 1U << j;
                g.adjacency[j] |= 1U << i;
            }
        }
    return g;
}
inline bool connected(unsigned mask, const std::vector<unsigned> &adjacency) {
    unsigned reached = mask & -mask, frontier = reached;
    while (frontier) {
        unsigned neighbors = 0;
        while (frontier) {
            int v = std::countr_zero(frontier);
            frontier &= frontier - 1;
            neighbors |= adjacency[v];
        }
        frontier = neighbors & mask & ~reached;
        reached |= frontier;
    }
    return reached == mask;
}

template <class Visitor>
void each_site_subset(const std::vector<Site> &sites, const Graph &graph, Visitor visit) {
    if (sites.size() >= std::numeric_limits<unsigned>::digits)
        throw std::length_error("induced subsets exceed site mask width");
    int size = sites.size();
    unsigned end = 1U << size;
    for (unsigned mask = 1; mask + 1 < end; ++mask) {
        if (!connected(mask, graph.adjacency))
            continue;
        Cluster sub;
        std::vector<Site> subset;
        for (int i = 0; i < size; ++i)
            if (mask & (1U << i)) {
                subset.push_back(sites[i]);
                sub.push_back({sites[i].basis, sites[i].cell});
            }

        visit(std::move(sub), subset);
    }
}

template <class Jobs, class Evaluate>
void evaluate_jobs(Jobs &jobs, const Limits &limits, Evaluate evaluate) {
    (void)limits;
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic, 1)                                                      \
    num_threads(limits.threads) if (limits.threads > 1 && jobs.size() > 1)
#endif
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        try {
            evaluate(jobs[j]);
        } catch (...) {
            jobs[j].error = std::current_exception();
        }
    }
}
} // namespace glc
