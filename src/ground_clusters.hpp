#pragma once
#include "linked_graphs.hpp"
#include "local_space.hpp"
#include "local_subsets.hpp"
#include "reference_diagonal.hpp"
#include "site_measurements.hpp"
#include "workspace.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif

namespace glc::experimental {
// Ground-state measurements share the Hamiltonian, frozen environment and
// geometric subcluster multiplicities. Each chooses its own wave support.
CompiledModel spin_product(const Prepared &);
struct GroundClusters {
    const CompiledModel &m;
    const Prepared *spin;
    int n;
    Limits limits;
    Prepared graph;
    int first;
    local_detail::BondTables tables;
    mutable local_detail::Workspace workspace;

    GroundClusters(const CompiledModel &model, const Prepared *p, const Model &geometry, int order,
                   Limits opts)
        : m(model), spin(p), n(order), limits(std::move(opts)),
          tables(local_detail::bond_tables(m, limits.kernel_cache_bytes)),
          workspace(limits.max_dense_workspace_bytes) {
        if ((!spin && limits.site_clusters) || n < 0 || limits.threads < 1 ||
            limits.threads > 256 || !limits.max_dense_workspace_bytes ||
            limits.worker_batch_size > 65536)
            throw std::invalid_argument("invalid ground measurement request or limits");
        if (limits.site_clusters)
            graph = site_inventory(*spin);
        else {
            graph.model = &geometry;
            if (spin)
                graph.diagonal_links = spin->diagonal_links;
            for (auto &v : m.terms)
                graph.terms.push_back({-1, v.sites, {}, {}});
        }
        first = graph.terms.size();
    }

    static bool contained(const std::vector<Site> &sites, const FactoredOperator &term,
                          Cell origin) {
        for (auto site : term.sites)
            if (!std::binary_search(sites.begin(), sites.end(),
                                    Site{site.cell + origin, site.basis}))
                return false;
        return true;
    }

    template <class Measure>
    void finite(const Cluster &c, const std::vector<Site> &sites, int order,
                const std::vector<local_detail::Action> &search, Measure measure) const {
        using namespace local_detail;
        std::vector<Action> h;
        if (limits.site_clusters) {
            for (std::size_t j = 0; j < m.terms.size(); ++j) {
                auto &op = m.terms[j];
                for (auto site : sites)
                    if (site.basis == op.sites.front().basis) {
                        Cell origin = site.cell - op.sites.front().cell;
                        if (contained(sites, op, origin))
                            h.emplace_back(op, origin, sites, tables[j].get());
                    }
            }
        } else
            for (auto i : c)
                if (i.term < first)
                    h.emplace_back(m.terms[i.term], i.origin, sites, tables[i.term].get());

        auto opts = limits;
        opts.selection_rules = false;
        std::optional<ReferenceDiagonal> diagonal;
        std::optional<product_layout> basis;
        if (spin && spin->ising) {
            // The local solver applies max_states to discovered rows.
            auto addresses = opts;
            addresses.max_states.reset();
            basis.emplace(*spin->model, sites, addresses);
            diagonal.emplace(*spin, *basis);
            if (opts.compact_states && !diagonal->certified &&
                !diagonal->certifies_sites(*basis, false))
                opts.compact_states = false;
        }
        Space s(m, sites, h, search, 0, order, opts, false, 2, false);
        if (diagonal) {
            if (s.ranked())
                s.energies = diagonal->values(*basis, s.ranks);
            else {
                std::vector<product_id> ranks;
                for (auto state : s.tuples)
                    ranks.push_back(std::inner_product(state->begin(), state->end(),
                                                       basis->strides.begin(), product_id{0}));
                s.energies = diagonal->values(*basis, ranks);
            }
        }
        Real width = *std::max_element(s.energies.begin(), s.energies.end());
        for (std::size_t i = 1; i < s.size(); ++i)
            if (!(s.energies[i] > 1e-14L * width))
                throw std::domain_error(
                    "ground measurements require a stable nondegenerate reference vacuum");
        measure(s, h);
    }

    template <class Subtract> void children(const Cluster &c, Subtract subtract) const {
        if (limits.site_clusters) {
            auto sites = cluster_sites(graph, c);
            std::vector<int> vertices(m.frames.size(), 1), edges(graph.model->bonds.size(), 1);
            auto g = induced_graph(*graph.model, sites, vertices, edges, edges);
            each_site_subset(sites, g,
                             [&](Cluster sub, const auto &) { subtract(std::move(sub)); });
        } else {
            auto children =
                spin && spin->ising ? proper_subsets(c) : local_detail::local_children(graph, c);
            for (auto &sub : children)
                subtract(std::move(sub));
        }
    }

    // Publish in a fixed order, even with multiple workers.
    template <class Weight, class Solve, class Reduce>
    void batches(const std::vector<Cluster> &clusters, Solve solve, Reduce reduce) const {
        std::size_t batch =
            limits.worker_batch_size ? limits.worker_batch_size : 2 * limits.threads;
        for (std::size_t begin = 0; begin < clusters.size();) {
            std::size_t end = begin + 1;
            while (end < clusters.size() && end - begin < batch &&
                   clusters[end].size() == clusters[begin].size())
                ++end;
            struct Job {
                std::size_t index;
                Weight weight;
                std::exception_ptr error;
                int workers = 1;
            };
            std::vector<Job> jobs(end - begin);
            for (std::size_t i = begin; i < end; ++i)
                jobs[i - begin].index = i;
            evaluate_jobs(jobs, limits, [&](Job &j) {
#ifdef GLC_HAVE_OPENMP
                j.workers = omp_get_num_threads();
#endif
                j.weight = solve(clusters[j.index]);
            });
            for (auto &j : jobs) {
                if (j.error)
                    std::rethrow_exception(j.error);
                reduce(clusters[j.index], j.weight, j.workers);
            }
            begin = end;
        }
    }
};
} // namespace glc::experimental
