#include "inventory_budget.hpp"
#include "renyi.hpp"
#include "compensated_sum.hpp"
#include "ground_clusters.hpp"
#include "local_bridge.hpp"
#include "local_graphs.hpp"
#include "renyi_blocks.hpp"
#include "site_order.hpp"

namespace glc::experimental {
namespace {
using Polynomial = std::vector<Matrix>;
using local_detail::Space;

Polynomial multiply(const Polynomial &a, const Polynomial &b) {
    Polynomial c(a.size(), Matrix::Zero(a[0].rows(), b[0].cols()));
    for (std::size_t n = 0; n < c.size(); ++n)
        for (std::size_t k = 0; k <= n; ++k)
            c[n].noalias() += a[k] * b[n - k];
    return c;
}

// Trace the last product without materializing another matrix series.
Series log_trace(const Polynomial &a, const Polynomial &b) {
    Series tr(a.size() - 1);
    for (std::size_t n = 0; n < a.size(); ++n) {
        Real sum = 0, err = 0;
        for (std::size_t k = 0; k <= n; ++k) {
            // Both factors are Hermitian coefficient by coefficient.
            const auto &u = a[k], &v = b[n - k];
            for (int i = 0; i < u.size(); ++i)
                detail::add_compensated(sum, err, (std::conj(u.data()[i]) * v.data()[i]).real());
        }
        tr.c[n] = sum + err;
    }
    return logarithm(tr);
}

Series renyi(const Polynomial &rho, int index) {
    if (index == 2)
        return -Real(1) * log_trace(rho, rho);
    // Binary powering in the truncated series ring. The cost depends
    // logarithmically on the index, with no tensor product of replicas.
    auto power = rho;
    unsigned m = unsigned(index - 1);
    for (unsigned bit = std::bit_floor(m) >> 1; bit; bit >>= 1) {
        power = multiply(power, power);
        if (bit & m)
            power = multiply(power, rho);
    }
    return (Real(1) / (1 - index)) * log_trace(power, rho);
}

Polynomial density(const Space &s, const std::vector<Vector> &psi, Mask mask) {
    int da = 1, db = 1;
    for (int i = 0; i < int(s.dims.size()); ++i)
        ((mask >> i) & 1 ? da : db) *= s.dims[i];
    // The complete product fits the checked Space index. Always trace
    // out the larger subsystem of the pure state.
    if (da > db) {
        mask = ~mask;
        std::swap(da, db);
    }
    Polynomial m(psi.size(), Matrix(da, db));
    for (int r = 0; r < int(s.size()); ++r) {
        int a = 0, b = 0;
        for (int i = 0; i < int(s.dims.size()); ++i) {
            int &x = (mask >> i) & 1 ? a : b;
            int level = s.ranked() ? s.digit(s.ranks[r], i) : (*s.tuples[r])[i];
            x = x * s.dims[i] + level;
        }
        for (std::size_t j = 0; j < m.size(); ++j)
            m[j](a, b) = psi[j][r];
    }
    Polynomial rho(m.size(), Matrix::Zero(da, da));
    for (std::size_t n = 0; n < m.size(); ++n)
        for (std::size_t k = 0; k <= n; ++k)
            rho[n].noalias() += m[k] * m[n - k].adjoint();
    return rho;
}

struct Weight {
    std::vector<Series> value;
    std::size_t masks = 0, states = 0, block = 0;
};

struct RenyiDriver : GroundClusters {
    const RenyiRequest &request;
    CutGeometry cuts;
    SiteOrder bound;
    bool parity = false;
    RenyiResult result;
    std::vector<Series> error;

    RenyiDriver(const CompiledModel &model, const Prepared *p, const Model &geometry, int order,
                const RenyiRequest &req, Limits opts)
        : GroundClusters(model, p, geometry, order, std::move(opts)), request(req),
          cuts(geometry, req.planes), error(req.indices.size(), Series(order)) {
        if (req.indices.empty() ||
            std::any_of(req.indices.begin(), req.indices.end(), [](int k) { return k < 2; }))
            throw std::invalid_argument("Renyi indices must be integers >= 2");
        limits.compact_states &= !spin && limits.selection_rules;
        if (limits.compact_states) {
            // Preserve the exhaustive vacuum stability screen, even for
            // a tiny denominator outside the reachable component.
            Real gap = std::numeric_limits<Real>::infinity(), width = 0;
            for (const auto &frame : m.frames) {
                const auto &e = frame.energies;
                if (e.size() > 1) {
                    gap = std::min(gap, (e[1] - e[0]).real());
                    width = std::max(width, (e[e.size() - 1] - e[0]).real());
                }
            }
            limits.compact_states = gap > 1e-14L * (n + 1) * width;
        }
        // Rotating the detached part on every replica commutes with all
        // whole-site permutations. Each certified odd bridge must thus
        // occur at least twice, even when the cut separates its ends.
        result.bridge_rule = !spin && limits.selection_rules && local_detail::odd_bridge_factors(m);
        if (limits.site_clusters)
            bound = site_order(*spin, limits, n, 0, false);
        // In a replica trace each two-level site flips evenly across all
        // copies. Scalar normalization factors also close. Existing XOR
        // filters thus apply to the unmarked high-field interaction graph.
        // Ising keeps its full reference screens; local terms can be factored.
        parity = limits.selection_rules && spin && !spin->ising && !limits.site_clusters &&
                 graph.terms.size() == spin->terms.size() &&
                 std::all_of(geometry.atoms.begin(), geometry.atoms.end(),
                             [](const Atom &a) { return a.twice_spin == 1; });
        result.values = error;
    }

    Weight solve(const Cluster &c) const {
        auto sites = cluster_sites(graph, c);
        auto masks = cuts.weights(sites);
        Weight w;
        w.value.assign(request.indices.size(), Series(n));
        // Retain the stability check even on a cluster without a crossing.
        if ((masks.empty() && !(spin && spin->ising)) ||
            (parity && !can_contribute(*spin, c, n, false)))
            return w;
        finite(c, sites, n, {}, [&](const Space &s, const auto &h) {
            if (masks.empty())
                return;
            // At most one bipartition is materialized per worker. d_A^2
            // never exceeds the complete number of product states.
            long double bytes = (n + 1.L) * (sizeof(Complex) * s.size() + sizeof(Matrix)) * 6 +
                                (n + 1.L) * sizeof(Real) * (request.indices.size() + 4);
            if (bytes > limits.max_dense_workspace_bytes)
                throw std::length_error("Renyi contraction exceeds max_local_workspace_bytes");
            local_detail::Workspace::Lease lease(workspace, std::size_t(bytes));
            auto psi = finite_vacuum_state(s.energies, s.embed(h), n);
            w.states = s.size();
            w.masks = masks.size();
            for (const auto &[mask, factor] : masks) {
                auto rho = density(s, psi, mask);
                w.block = std::max(w.block, std::size_t(rho.front().rows()));
                for (std::size_t j = 0; j < request.indices.size(); ++j)
                    w.value[j] = w.value[j] + factor * renyi(rho, request.indices[j]);
            }
        });
        return w;
    }

    struct Job {
        const Cluster *cluster;
        std::vector<int> order;
        std::vector<Mask> cuts;
        std::map<GraphKey, std::size_t> colors;
        std::vector<std::vector<Series>> values;
        std::size_t states = 0, block = 0;
        int workers = 1;
        std::exception_ptr error;
    };

    void solve(Job &job) const {
#ifdef GLC_HAVE_OPENMP
        job.workers = omp_get_num_threads();
#endif
        auto sites = cluster_sites(graph, *job.cluster);
        // Space discovers a ball of radius floor(order/2). A replica
        // can close through another copy, so keep the full forward ball
        // of radius n. Only the support search sees the doubled order.
        finite(*job.cluster, sites, 2 * n, {}, [&](const Space &s, const auto &h) {
            long double rows = s.size();
            long double area = rows;
            // Allow for both endpoint dictionaries, union-find, edge
            // records and the ordering of each block, including tuple keys.
            long double indexing = s.compact ? rows * (512.L + sizeof(int) * s.dims.size() * 2) : 0;
            auto estimate = [&] {
                return indexing +
                       (n + 1.L) *
                           (sizeof(Complex) * (3 * rows + 4 * area) + 6 * sizeof(Matrix) +
                            sizeof(Real) * (request.indices.size() * (2 + job.cuts.size()) + 4));
            };
            if (estimate() > limits.max_dense_workspace_bytes)
                throw std::length_error("Renyi contraction exceeds max_local_workspace_bytes");
            if (s.compact) {
                local_detail::Workspace::Lease preflight(workspace, std::size_t(indexing));
                for (Mask mask : job.cuts)
                    area = std::max(area, replica::area_bound(s, mask));
            }
            if (estimate() > limits.max_dense_workspace_bytes)
                throw std::length_error("Renyi blocks exceed max_local_workspace_bytes");
            local_detail::Workspace::Lease lease(workspace, std::size_t(estimate()));
            auto psi = finite_vacuum_state(s.energies, s.embed(h), n);
            job.states = s.size();
            if (!s.compact) {
                for (Mask mask : job.cuts) {
                    auto rho = density(s, psi, mask);
                    job.block = std::max(job.block, std::size_t(rho.front().rows()));
                    auto &values = job.values.emplace_back();
                    for (int q : request.indices)
                        values.push_back(renyi(rho, q));
                }
                return;
            }
            std::vector<int> first(s.size());
            for (int i = 0; i < int(s.size()); ++i) {
                int &k = first[i];
                while (k <= n && psi[k][i] == Complex{})
                    ++k;
            }
            for (Mask mask : job.cuts)
                job.values.push_back(
                    replica::contract(s, psi, first, mask, request.indices, job.block));
        });
    }

    // A graph key forgets positions, never the Hamiltonian. Use the
    // unmarked isomorphism to transport each cut into its representative.
    // A marked isomorphism (possibly exchanging A and B) then suffices
    // to reuse a scalar entropy. No spatial multiplicity is inferred.
    template <class Reduce> void grouped(const std::vector<Cluster> &clusters, Reduce reduce) {
        std::optional<local_detail::LocalGraphs> graphs;
        if (limits.kernel_cache_bytes &&
            std::all_of(m.terms.begin(), m.terms.end(),
                        [](const auto &op) { return op.filters.empty(); }))
            graphs.emplace(m);
        struct Image {
            std::size_t cluster, job;
            std::vector<std::pair<std::size_t, Real>> terms;
        };
        for (std::size_t begin = 0; begin < clusters.size();) {
            std::map<GraphKey, std::size_t> by_graph;
            std::vector<Job> jobs;
            std::vector<Image> images;
            std::size_t end = begin;
            // Bound temporary geometry and scalar result storage. A batch
            // boundary can cost a cache hit but never a translated weight.
            std::size_t budget = limits.kernel_cache_bytes;
            auto batch = limits.worker_batch_size ? limits.worker_batch_size : 2 * limits.threads;
            while (end < clusters.size() && clusters[begin].size() == clusters[end].size()) {
                auto &c = clusters[end];
                auto sites = cluster_sites(graph, c);
                auto masks = cuts.weights(sites);
                if (masks.empty()) {
                    ++end;
                    continue;
                }
                std::size_t key_bytes = 192 + sizeof(int) * (1 + sites.size() * (sites.size() + 1));
                std::size_t cost = 512 + key_bytes +
                                   masks.size() * (key_bytes + 128 +
                                                   request.indices.size() *
                                                       (sizeof(Series) + (n + 1) * sizeof(Real)));
                if (graphs && !jobs.empty() && cost > budget)
                    break;
                if ((!graphs || limits.worker_batch_size) && images.size() >= batch)
                    break;
                bool reuse = graphs && cost <= budget;
                budget -= std::min(budget, cost);
                CanonicalGraph canonical;
                auto index = jobs.size();
                if (reuse) {
                    canonical = (*graphs)(c, sites);
                    index = by_graph.try_emplace(std::move(canonical.key), index).first->second;
                }
                if (index == jobs.size()) {
                    auto &job = jobs.emplace_back();
                    job.cluster = &c;
                    job.order = canonical.order;
                }
                Job &job = jobs[index];
                auto &image = images.emplace_back();
                image.cluster = end++;
                image.job = index;
                Mask all = (Mask(1) << sites.size()) - 1;
                for (auto [mask, factor] : masks) {
                    std::size_t slot = job.cuts.size();
                    Mask mapped = mask;
                    if (reuse) {
                        auto key = (*graphs)(c, sites, {}, mask).key;
                        auto reverse = (*graphs)(c, sites, {}, all ^ mask).key;
                        slot = job.colors.try_emplace(std::min(key, reverse), slot).first->second;
                        if (slot == job.cuts.size()) {
                            mapped = 0;
                            for (std::size_t p = 0; p < sites.size(); ++p)
                                mapped |= ((mask >> canonical.order[p]) & 1) << job.order[p];
                        }
                    }
                    if (slot == job.cuts.size())
                        job.cuts.push_back(mapped);
                    image.terms.emplace_back(slot, factor);
                }
            }
            evaluate_jobs(jobs, limits, [&](Job &job) { solve(job); });
            for (auto &job : jobs) {
                if (job.error)
                    std::rethrow_exception(job.error);
                ++result.finite_solves;
                result.contractions += job.cuts.size();
                result.largest_block = std::max(result.largest_block, job.block);
            }
            for (auto &image : images) {
                const Job &job = jobs[image.job];
                Weight w{std::vector<Series>(request.indices.size(), Series(n)), image.terms.size(),
                         job.states};
                for (auto [slot, factor] : image.terms)
                    for (std::size_t j = 0; j < w.value.size(); ++j)
                        w.value[j] = w.value[j] + factor * job.values[slot][j];
                reduce(clusters[image.cluster], w, job.workers);
            }
            begin = end;
        }
    }

    RenyiResult run(Progress progress) {
        auto opts = limits;
        opts.selection_rules = parity;
        ClusterFilter filter;
        if (result.bridge_rule)
            filter = [&](const Cluster &c) {
                return local_detail::leaves_possible(graph, c, n, 0, result.rejected_extensions,
                                                     true);
            };
        auto clusters =
            enumerate_clusters(parity ? *spin : graph, limits.site_clusters ? bound.limit : n, opts,
                               progress, true, false, nullptr, filter, {.concurrent_filter = true});
        if (result.bridge_rule)
            result.pruned_bridges = local_detail::prune_bridges(clusters, graph, n, false);
        result.clusters = clusters.size();
        std::map<Cluster, std::vector<Series>> previous;
        glc::detail::inventory_budget storage{limits.max_support_workspace_bytes};
        storage.clusters(clusters);
        auto reduce = [&](const Cluster &c, Weight &w, int workers) {
            result.workers = std::max(result.workers, workers);
            if (!w.masks)
                return; // A child cannot cross a plane missed by its parent.
            result.solves++;
            result.states = std::max(result.states, w.states);
            result.masks += w.masks;
            result.largest_block = std::max(result.largest_block, w.block);
            auto minimum =
                result.bridge_rule ? local_detail::bridge_minimum(graph, c, false) : c.size();
            // Shifting a child only reindexes the complete sum of interface
            // placements. Each occurrence of that child contributes once.
            children(c, [&](Cluster sub) {
                auto it = previous.find(canonicalize(graph, std::move(sub)).terms);
                if (it != previous.end())
                    for (std::size_t j = 0; j < w.value.size(); ++j)
                        w.value[j] = w.value[j] - it->second[j];
            });
            for (std::size_t j = 0; j < w.value.size(); ++j) {
                for (int k = 0; k <= n; ++k) {
                    auto &x = w.value[j].c[k];
                    if (!std::isfinite(x))
                        throw std::overflow_error("nonfinite Renyi entropy");
                    // Across all replicas each active site must change at
                    // least twice. In a term expansion each term must occur.
                    if (k < 2 ||
                        (limits.site_clusters ? bound.sites(k) : std::size_t(k)) < minimum) {
                        result.residual = std::max(result.residual, std::abs(x));
                        x = 0;
                    } else
                        detail::add_compensated(result.values[j].c[k], error[j].c[k], x);
                }
            }
            if (c.size() < clusters.back().size()) {
                storage.key(previous, c);
                storage.payload(w.value);
                previous.emplace(c, std::move(w.value));
            }
        };
        if (!spin && limits.selection_rules)
            grouped(clusters, reduce);
        else {
            batches<Weight>(clusters, [&](const Cluster &c) { return solve(c); }, reduce);
            result.finite_solves = result.solves;
            result.contractions = result.masks;
        }
        for (std::size_t j = 0; j < error.size(); ++j)
            result.values[j] = result.values[j] + error[j];
        result.workspace = workspace.peak();
        return std::move(result);
    }
};
} // namespace

RenyiResult renyi_entropy(const Model &m, const Reference &ref, int n, const RenyiRequest &req,
                          Limits opts, Progress progress) {
    auto p = prepare_zero_temperature(m, {}, ref);
    if (opts.site_clusters)
        center_site_perturbation(p);
    auto cm = spin_product(p);
    return RenyiDriver(cm, &p, m, n, req, opts).run(std::move(progress));
}

RenyiResult renyi_entropy(const CompiledModel &m, int n, const RenyiRequest &req, Limits opts,
                          Progress progress) {
    auto geometry = cut_model(m, req.planes);
    return RenyiDriver(m, nullptr, geometry, n, req, opts).run(std::move(progress));
}
} // namespace glc::experimental
