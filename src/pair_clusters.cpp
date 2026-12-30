#include "inventory_budget.hpp"
#include "abstract_pairs.hpp"
#include "affine_observable.hpp"
#include "coupled.hpp"
#include "finite_kernels.hpp"
#include "glc/pairs.hpp"
#include "glc/timing.hpp"
#include "pair_ising.hpp"
#include "pair_jobs.hpp"
#include "particle_grading.hpp"
#include "symmetry_internal.hpp"
#include <algorithm>
#include <bitset>
#include <chrono>
#include <limits>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif

namespace glc {
namespace pair_detail {
Jobs::Jobs(const Prepared &p, const Limits &l, GroundResult &r, PairInteraction &s,
           const Target *t)
    : prepared(p), limits(l), ground(r), pairs(s), target(t),
      graphs(p, l, s.order, r.pair_graphs, l.kernel_cache_bytes, {}, s.coupled.has_value()) {
    auto &b = pairs.batching;
    b.cluster_limit = l.threads == 1        ? 1
                      : l.worker_batch_size ? l.worker_batch_size
                                            : std::size_t(l.threads) * 2;
    b.workspace_limit =
        l.max_pair_workspace_bytes ? l.max_pair_workspace_bytes : Limits::default_workspace_bytes;
}

// Estimate before allocating any wave histories. Use the tensor-product
// bound even for compact jobs and include probe-only spectator sites.
// Charge the whole solve until publication, including its pending result.
std::size_t workspace_estimate(const Prepared &prepared, const Cluster &cluster,
                               const std::vector<Site> &locations,
                               const std::vector<LocalPairProbe> &sources, std::size_t order,
                               const Limits &limits, bool direct, bool coupled) {
    const long double sites = locations.size(), probes = sources.size();
    long double d = 1, doubles = 0;
    for (auto site : locations) {
        const int spin = prepared.model->atoms[site.basis].twice_spin;
        doubles += spin >= 2;
        const auto index_limit = std::numeric_limits<int>::max();
        d = std::min<long double>(limits.max_states.value_or(index_limit), d * (spin + 1));
    }
    // The lower-energy projector can occupy the entire component.
    const auto pairs = sites * (sites - 1) / 2 + doubles;
    const auto width = direct ? d : std::max(sites, pairs);
    const long double powers = order + 1;
    // Largest sector history, source and vacuum vectors, scratch matrices,
    // PCAT rotations, retained Hamiltonians and transformed amplitudes.
    long double history = powers * (d * (width + 2 * probes + 4) + 20 * width * width +
                                    8 * width * probes + probes * probes);
    if (coupled)
        history += experimental::additional_history(d, sites + pairs, probes, order);
    // Bound triplet assembly and compressed operators by the maximum
    // number of local targets for each column, before merging duplicates.
    long double targets = 0;
    for (auto term : cluster)
        targets += prepared.terms[term.term].h.rows();
    for (const auto &probe : sources)
        targets += probe.op->rows();
    const long double sparse = 4 * d * targets * sizeof(Eigen::Triplet<Complex>);
    const long double estimate = sizeof(Complex) * history + sparse + d * (256 + 4 * sites);
    // The compact solve can visit a tiny subset of a product whose dense
    // estimate cannot be represented. In automatic mode this job runs alone.
    // An explicit budget still requires a representable conservative bound.
    if (estimate >= std::numeric_limits<std::size_t>::max()) {
        if (coupled || limits.max_pair_workspace_bytes)
            throw std::length_error("pair workspace estimate exceeds max_pair_workspace_bytes");
        return Limits::default_workspace_bytes;
    }
    return std::size_t(estimate);
}

void merge_support(PairInteraction &pairs, const PairInteraction &s) {
    pairs.ising_conserving += s.ising_conserving;
    pairs.ising_parity += s.ising_parity;
    pairs.ising_energy += s.ising_energy;
    pairs.compact_frozen += s.compact_frozen;
    pairs.probe_batch_splits += s.probe_batch_splits;
    pairs.largest_probe_candidates =
        std::max(pairs.largest_probe_candidates, s.largest_probe_candidates);
    pairs.largest_source_entries = std::max(pairs.largest_source_entries, s.largest_source_entries);
    pairs.largest_unpacked_source_entries =
        std::max(pairs.largest_unpacked_source_entries, s.largest_unpacked_source_entries);
    pairs.largest_states = std::max(pairs.largest_states, s.largest_states);
    pairs.largest_pair_block = std::max(pairs.largest_pair_block, s.largest_pair_block);
    pairs.largest_pair_history = std::max(pairs.largest_pair_history, s.largest_pair_history);
}

void Jobs::submit(const Cluster &cluster, std::vector<Site> sites,
                  std::vector<LocalPairProbe> probes, bool hamiltonian, Publish publish) {
    Job job;
    job.cluster = &cluster;
    job.sites = std::move(sites);
    job.probes = std::move(probes);
    job.hamiltonian = hamiltonian;
    job.publish = std::move(publish);
    auto &b = pairs.batching;
    const auto cost = workspace_estimate(prepared, cluster, job.sites, job.probes, pairs.order,
                                         limits, target != nullptr, pairs.coupled.has_value());
    if (!pending.empty() &&
        (cluster.size() != pending.front().cluster->size() || cost > b.workspace_limit - bytes))
        flush();
    // An explicit budget or a mandatory full-product coupled solve
    // also binds a single finite job.
    if ((limits.max_pair_workspace_bytes || pairs.coupled) && cost > b.workspace_limit)
        throw std::length_error("pair workspace estimate exceeds max_pair_workspace_bytes");
    // Only identify vertices after flushing the previous support level.
    // The ungrouped response remains available as an independent control.
    if (graphs.enabled() && (job.probes.empty() || limits.reuse_response)) {
        ScopedTiming timing(ground.phase_seconds, "pair_graph_isomorphism");
        // At maximal order there is no parent. In a product reference the
        // graph also fixes every subcluster of each marked source. Ising
        // exterior corrections still depend on the individual embedding.
        const bool linked = pairs.coupled && hamiltonian && !prepared.ising &&
                            !cluster.empty() && cluster.size() == pairs.order;
        job.graph = graphs.lookup(cluster.size(), cluster, job.sites, job.probes, linked);
        if (job.graph.hit && !job.probes.empty()) {
            --ground.response_solves;
            if (hamiltonian) {
                --ground.response_shared_with_pairs;
                ++ground.shared_pair_cache_hits;
            }
        }
    }
    bytes += cost;
    b.largest_job_bytes = std::max(b.largest_job_bytes, cost);
    // A cache hit needs ordered publication, but occupies no worker. Still
    // charge its full workspace and respect user-specified placement limits.
    queued_solves += !job.graph.hit;
    pending.push_back(std::move(job));
    const bool automatic = pairs.coupled && limits.threads > 1 && !limits.worker_batch_size;
    if ((automatic ? queued_solves : pending.size()) >= b.cluster_limit ||
        bytes >= b.workspace_limit)
        flush();
}

void Jobs::flush() {
    if (pending.empty())
        return;
    std::vector<int> owners;
    for (int i = 0; i < int(pending.size()); ++i)
        if (!pending[i].graph.hit)
            owners.push_back(i);
    const int count = int(owners.size());
    auto &b = pairs.batching;
    b.batches += count != 0;
    b.solves += owners.size();
    b.largest_batch = std::max(b.largest_batch, owners.size());
    b.peak_batch_bytes = std::max(b.peak_batch_bytes, bytes);
    const bool higher = pairs.double_occupancy;
    auto solve = [&](int j) {
        auto &job = pending[j];
        job.stats.double_occupancy = higher;
        if (pairs.coupled)
            job.stats.coupled.emplace();
        const auto start = Clock::now();
        try {
            job.result = pair_cluster_kernel(prepared, *job.cluster, job.sites, pairs.order,
                                             job.probes, limits, job.stats, !job.hamiltonian, target);
        } catch (...) {
            job.error = std::current_exception();
        }
        job.seconds = seconds_since(start);
    };
#ifdef GLC_HAVE_OPENMP
    const int team = std::min(count, limits.threads);
    if (team > 1) {
#pragma omp parallel for num_threads(team) schedule(dynamic, 1)
        for (int j = 0; j < count; ++j) {
            pending[owners[j]].worker = omp_get_thread_num();
            solve(owners[j]);
        }
    } else
#endif
        for (int j = 0; j < count; ++j)
            solve(owners[j]);

    // No worker touches linked weights, image projections or the output.
    // Re-throw in traversal order, including errors from prior reductions.
    std::bitset<256> active, hamiltonian, response;
    for (auto &job : pending) {
        if (job.error)
            std::rethrow_exception(job.error);
        if (job.graph.hit) {
            auto mapped = job.graph.restored();
            if (job.graph.linked)
                mapped.stage = FinitePair::Stage::linked_last;
            job.publish(job.sites, mapped);
            continue;
        }
        if (job.graph.linked)
            job.result.stage = FinitePair::Stage::capture_last;
        else
            job.graph.save(job.result);
        active.set(job.worker);
        if (job.hamiltonian)
            hamiltonian.set(job.worker);
        if (!job.probes.empty())
            response.set(job.worker);
        const auto &s = job.stats;
        pairs.compact_solves += s.compact_solves;
        pairs.full_solves += s.full_solves;
        pairs.pruned_probe_solves += s.pruned_probe_solves;
        pairs.factorized_probe_solves += s.factorized_probe_solves;
        merge_support(pairs, s);
        ground.phase_seconds[job.hamiltonian ? "pair_kernels" : "response_kernels"] += job.seconds;
        job.publish(job.sites, job.result);
        if (job.graph.linked) {
            // The owner has run both subtractions and checked all forbidden
            // powers. The probes have been written back in finite column order.
            auto &f = job.result;
            for (auto *v : {&f.hopping, &f.single_block, &f.interaction, &f.conversion,
                            &f.single_transitions, &f.pair_transitions, &f.vacuum_transitions})
                if (!v->empty())
                    v->erase(v->begin(), v->end() - 1);
            job.graph.save(f);
        }
    }
    b.workers = std::max(b.workers, int(active.count()));
    b.hamiltonian_workers = std::max(b.hamiltonian_workers, int(hamiltonian.count()));
    b.response_workers = std::max(b.response_workers, int(response.count()));
    ground.worker_threads = std::max(ground.worker_threads, b.workers);
    pending.clear();
    queued_solves = bytes = 0;
}
} // namespace pair_detail

namespace {
// Each child is stored in its own translated site basis. Keep both matrix
// indices until subtraction is complete, then collapse the anchor translation.
struct Weight {
    std::vector<Site> sites;
    std::vector<std::pair<int, int>> pairs;
    Series vacuum;
    std::vector<Sparse> hopping, interaction, single_block, conversion;
};
void subtract(const Weight &sub, Cell shift, const std::vector<Site> &parent, FinitePair &w) {
    std::vector<int> sites, pairs;
    for (auto site : sub.sites) {
        site.cell = site.cell + shift;
        auto it = std::lower_bound(parent.begin(), parent.end(), site);
        if (it == parent.end() || *it != site)
            throw std::logic_error("missing translated site in pair subtraction");
        sites.push_back(it - parent.begin());
    }
    // Occupancy depends on the actual site spin. Remap both endpoints,
    // preserving a normalized double as a single basis vector.
    for (auto [i, j] : sub.pairs) {
        auto key = std::pair{sites[i], sites[j]};
        auto it = std::lower_bound(w.pairs.begin(), w.pairs.end(), key);
        if (it == w.pairs.end() || *it != key)
            throw std::logic_error("missing translated double or pair");
        pairs.push_back(it - w.pairs.begin());
    }
    w.vacuum = w.vacuum - sub.vacuum;
    auto subtract_block = [](const std::vector<Sparse> &src, std::vector<Matrix> &dst,
                             const std::vector<int> &rows, const std::vector<int> &cols) {
        for (std::size_t n = 1; n < src.size(); ++n)
            for (int col = 0; col < src[n].outerSize(); ++col)
                for (Sparse::InnerIterator it(src[n], col); it; ++it)
                    dst[n](rows[it.row()], cols[it.col()]) -= it.value();
    };
    subtract_block(sub.hopping, w.hopping, sites, sites);
    subtract_block(sub.interaction, w.interaction, pairs, pairs);
    subtract_block(sub.single_block, w.single_block, sites, sites);
    subtract_block(sub.conversion, w.conversion, pairs, sites);
}

void embed_pair(const std::vector<Site> &sites, const FinitePair &w, std::size_t first,
                PairResult &out) {
    const std::size_t order = out.pairs.order;
    std::vector<std::pair<PairType, Cell>> types;
    for (auto [i, j] : w.pairs) {
        Site a = sites[i], b = sites[j];
        types.push_back({{a.basis, b.basis, b.cell - a.cell}, a.cell});
    }
    auto accumulate = [&](auto &map, const auto &key, Complex value, std::size_t n) {
        if (value == Complex{})
            return;
        auto &coeff = map.try_emplace(key, order + 1).first->second;
        coeff[n] += value;
    };
    for (std::size_t n = first; n <= order; ++n) {
        const auto k = w.stage == FinitePair::Stage::linked_last ? 0 : n;
        for (std::size_t i = 0; !w.hopping.empty() && i < sites.size(); ++i)
            for (std::size_t j = 0; j < sites.size(); ++j) {
                Site a = sites[i], b = sites[j];
                accumulate(out.ground.hopping, HoppingKey{a.basis, b.basis, b.cell - a.cell},
                           w.hopping[k](i, j), n);
                if (auto &kernels = out.pairs.coupled)
                    accumulate(kernels->single, HoppingKey{a.basis, b.basis, b.cell - a.cell},
                               w.single_block[k](i, j), n);
            }
        if (auto &kernels = out.pairs.coupled)
            for (std::size_t i = 0; i < types.size(); ++i)
                for (std::size_t j = 0; j < sites.size(); ++j) {
                    auto &[a, row] = types[i];
                    accumulate(kernels->conversion,
                               ConversionKey{a, sites[j].basis, sites[j].cell - row},
                               w.conversion[k](i, j), n);
                }
        for (std::size_t i = 0; i < types.size(); ++i)
            for (std::size_t j = 0; j < types.size(); ++j) {
                auto &[a, row] = types[i];
                auto &[b, col] = types[j];
                accumulate(out.pairs.coefficients, PairKey{a, b, col - row}, w.interaction[k](i, j),
                           n);
            }
    }
}

void check_pairs(const PairInteraction &pairs) {
    for (const auto &[key, c] : pairs.coefficients) {
        auto partner = pairs.coefficients.find({key.column, key.row, Cell{} - key.displacement});
        if (partner == pairs.coefficients.end())
            throw std::runtime_error("missing conjugate pair key");
        for (std::size_t n = 0; n < c.size(); ++n) {
            Complex conjugate = std::conj(partner->second[n]);
            if (!std::isfinite(std::abs(c[n])) ||
                std::abs(c[n] - conjugate) > 1e-9L * (1 + std::abs(c[n])))
                throw std::runtime_error("embedded pair interaction lost Hermiticity");
        }
    }
}
} // namespace

PairResult two_particle(const Model &model, const Observable &q, std::size_t order, Limits limits,
                        Progress progress, const std::vector<Observable> &probes) {
    return two_particle(model, q, Reference{}, order, limits, std::move(progress), probes);
}

PairResult two_particle(const Model &model, const Observable &q, const Reference &reference,
                        std::size_t order, Limits limits, Progress progress,
                        const std::vector<Observable> &probes, const ParticleNumbers &numbers) {
    return pair_detail::expand(model, q, reference, order, limits, std::move(progress), probes,
                               numbers, nullptr);
}

PairResult pair_detail::expand(const Model &model, const Observable &q, const Reference &reference,
                               std::size_t order, Limits limits, Progress progress,
                               const std::vector<Observable> &probes,
                               const ParticleNumbers &numbers, Target *target, bool coupled) {
    if (coupled) {
        if (target || q.enabled || limits.use_symmetry)
            throw std::invalid_argument(
                "coupled spin expansion requires translations and dynamic probes only");
    }
    if (reference.has_auxiliary_field() && !coupled)
        throw std::invalid_argument("auxiliary_field does not support pair calculations");
    const bool ising = reference.kind == Reference::Kind::Ising;
    if (limits.use_symmetry && !limits.symmetry && !probes.empty())
        limits.symmetry = std::make_shared<SymmetryRequest>();
    if ((limits.site_clusters && !limits.abstract_graphs) || limits.site_level_bound ||
        limits.require_site_certificate || !limits.parity_bloch || !limits.projective_bloch)
        throw std::invalid_argument("two_particle requires interaction clusters and "
                                    "projective Bloch normalization");
    model.validate();
    const bool higher = std::any_of(model.atoms.begin(), model.atoms.end(),
                                    [](const Atom &a) { return a.twice_spin > 1; });
    if (ising && !numbers.empty())
        throw std::invalid_argument("particle_grading is only for high_field spin pairs");
    if (limits.threads < 1 || limits.threads > 256)
        throw std::invalid_argument("threads must be in [1,256]");
#ifndef GLC_HAVE_OPENMP
    if (limits.threads > 1)
        throw std::invalid_argument("this build has no OpenMP support");
#endif
    if (limits.worker_batch_size > 65536)
        throw std::invalid_argument("worker_batch_size must be <=65536 (zero selects automatic)");
    if (!probes.empty() && order > 12)
        throw std::invalid_argument("rooted pair response supports order <=12");
    auto start = std::chrono::steady_clock::now();
    PairResult out;
    if (!ising)
        out.grading = resolve_particle_grading(model, numbers, reference);
    auto prepare = [&](const Observable &op) {
        return prepare_pair_operators(model, op, reference, out.grading);
    };
    auto prepared = prepare({});
    // No one-particle endpoint, graph or support filters apply to pair transfer.
    auto unpruned = limits;
    unpruned.selection_rules = false;
    unpruned.use_symmetry = symmetry_detail::enabled(limits);
    auto &stats = out.pairs;
    stats.order = order;
    stats.double_occupancy = higher;
    if (limits.abstract_graphs) {
        if (target || coupled || !probes.empty() || !limits.site_graphs || limits.use_symmetry)
            throw std::invalid_argument("abstract_graphs needs full pair interactions with site "
                                        "graphs, without pair weights or spatial symmetry");
        topology::spin_pairs(q.enabled ? prepare(q) : std::move(prepared), out, limits, progress);
        check_pairs(stats);
        return out;
    }
    if (coupled)
        stats.coupled.emplace();
    // Reject an absent or unbounded bare projector before enumerating clusters.
    std::optional<pair_detail::IsingWeights> frozen;
    if (ising || target)
        frozen.emplace(prepared, limits, out, target);
    ClusterFilter filter;
    if (target && target->flip_support)
        filter = [&](const Cluster &c) {
            return target->possible(prepared, c, order, Target::Support::Prefix);
        };
    auto clusters = enumerate_clusters(prepared, order, unpruned, progress, true, true, nullptr,
                                       filter, {.concurrent_filter = true,
                                                .stats = &out.ground.enumeration,
                                                .shared_exterior = coupled && ising});
    if (filter)
        std::erase_if(clusters, [&](const Cluster &c) {
            return c.size() < order &&
                   !target->possible(prepared, c, order, Target::Support::Hamiltonian);
        });
    stats.clusters = clusters.size();
    // A separate full-product ground pass would defeat compact assembly.
    // Its vacuum energy is already available in every pair frame. Evaluate
    // other static insertions as an extra rooted vacuum-to-vacuum channel.
    std::optional<Prepared> insertion;
    if (higher || ising || target || coupled) {
        out.ground.energy = Series(order, prepared.background_energy);
        out.ground.expectation = Series(order);
        out.ground.has_observable = q.enabled;
        out.ground.clusters = clusters.size();
        if (q.enabled) {
            insertion.emplace(prepare(q));
            if (!ising && limits.reference_observable_identity)
                if (auto factor = affine_reference_observable(model, q, reference)) {
                    out.ground.observable_from_reference_energy = true;
                    out.ground.reference_observable_factor = *factor;
                    out.ground.expectation.c[0] = insertion->background_observable;
                    insertion.reset();
                }
        }
    } else {
        out.ground = zero_temperature(model, q, reference, order, limits, false);
    }
    out.ground.flavors = excitation_flavors(model, {});
    if (!frozen)
        for (std::size_t i = 0; i < model.atoms.size(); ++i) {
            auto &h = out.ground.hopping[{int(i), int(i), {}}];
            h.resize(order + 1);
            h[0] = out.grading[i].gaps[1];
            if (coupled)
                stats.coupled->single[{int(i), int(i), {}}] = h;
            if (Real u = out.grading[i].double_interaction; u != 0) {
                PairType t{int(i), int(i), {}};
                auto &row = stats.coefficients[{t, t, {}}];
                row.resize(order + 1);
                row[0] = u;
            }
        }
    if (insertion && order > 12)
        throw std::invalid_argument("rooted pair static observables support order <=12");
    std::map<Cluster, Weight> previous;
    glc::detail::inventory_budget storage{limits.max_support_workspace_bytes};
    storage.clusters(clusters);
    auto reduce = [&](const Cluster &cluster, const std::vector<Site> &sites, FinitePair &w) {
        if (w.stage == FinitePair::Stage::linked_last) {
            if (frozen || !coupled || cluster.size() != order)
                throw std::logic_error("invalid cached coupled weight");
            out.ground.energy.c[order] += w.vacuum.c[order];
            embed_pair(sites, w, order, out);
            return;
        }
        if (frozen) {
            // The bare diagonal was embedded independently of the term inventory.
            PairResult active;
            active.pairs.order = order;
            if (coupled)
                active.pairs.coupled.emplace();
            embed_pair(sites, w, 1, active);
            ScopedTiming timing(out.ground.phase_seconds, "ising_pair_boundary_and_subtraction");
            frozen->reduce(cluster, sites, w, std::move(active.ground.hopping),
                           std::move(active.pairs.coefficients), std::move(active.pairs.coupled),
                           storage);
            return;
        }
        for (std::size_t i = 0; i < sites.size(); ++i) {
            int a = sites[i].basis;
            w.hopping[0](i, i) -= out.ground.hopping.at({a, a, {}})[0];
            if (coupled)
                w.single_block[0](i, i) -= out.grading[a].gaps[1];
        }
        // The isolated double is seeded once per cell, including at order zero.
        for (int k = 0; k < int(w.pairs.size()); ++k) {
            auto [i, j] = w.pairs[k];
            if (i == j)
                w.interaction[0](k, k) -= out.grading[sites[i].basis].double_interaction;
        }
        // The subset iterator lists occurrences, including multiple translations
        // of one canonical child. Disconnected increments vanish identically.
        for (const auto &sub : proper_subsets(cluster)) {
            auto child = canonicalize(prepared, sub);
            auto found = previous.find(child.terms);
            if (found != previous.end())
                subtract(found->second, child.shift, sites, w);
        }
        // A single spin-half onsite term has a vacuum and a hopping block
        // but no pair states. Its hopping still enters every parent subtraction.
        for (std::size_t n = 0; n < cluster.size(); ++n) {
            Real residual = w.hopping[n].norm();
            if (!w.pairs.empty())
                residual = std::max(residual, w.interaction[n].norm());
            if (coupled)
                residual = std::max({residual, w.single_block[n].norm(), w.conversion[n].norm()});
            if (higher || coupled)
                residual = std::max(residual, std::abs(w.vacuum.c[n]));
            stats.forbidden_weight_residual = std::max(stats.forbidden_weight_residual, residual);
            if (!std::isfinite(residual) || residual > 1e-9L * (1 + w.perturbation_norm))
                throw std::runtime_error(
                    "pair subcluster subtraction left a forbidden coefficient");
        }
        if (higher || coupled)
            for (std::size_t n = cluster.size(); n <= order; ++n)
                out.ground.energy.c[n] += w.vacuum.c[n];
        embed_pair(sites, w, cluster.size(), out);
        if (cluster.size() < order) {
            Weight child{sites, w.pairs, w.vacuum, {}, {}, {}, {}};
            if (coupled) {
                child.single_block.resize(order + 1);
                child.conversion.resize(order + 1);
            }
            child.hopping.resize(order + 1);
            if (!w.pairs.empty())
                child.interaction.resize(order + 1);
            for (std::size_t n = cluster.size(); n <= order; ++n) {
                child.hopping[n] = w.hopping[n].sparseView(0, 0);
                if (coupled) {
                    child.single_block[n] = w.single_block[n].sparseView(0, 0);
                    child.conversion[n] = w.conversion[n].sparseView(0, 0);
                }
                if (!w.pairs.empty())
                    child.interaction[n] = w.interaction[n].sparseView(0, 0);
            }
            storage.key(previous, cluster);
            storage.payload(child.sites);
            storage.payload(child.pairs);
            storage.payload(child.vacuum);
            storage.payload(child.hopping);
            storage.payload(child.interaction);
            storage.payload(child.single_block);
            storage.payload(child.conversion);
            previous.emplace(cluster, std::move(child));
        }
    };
    auto &times = out.ground.phase_seconds;
    const bool share = (!probes.empty() || insertion) && limits.reuse_response;
    if (!share) {
        if (symmetry_detail::enabled(limits)) {
            PairPass pass{clusters, reduce};
            rooted_probe_response(prepared, {}, {}, order, unpruned, out.ground, {}, false, &stats,
                                  &pass, false, target);
        } else {
            pair_detail::Jobs jobs(prepared, limits, out.ground, stats, target);
            jobs.complete_onsite(std::vector<std::size_t>(model.atoms.size()));
            for (const auto &cluster : clusters)
                jobs.submit(cluster, cluster_sites(prepared, cluster), {}, true,
                            [&reduce, &cluster](const auto &sites, FinitePair &w) {
                                reduce(cluster, sites, w);
                            });
            jobs.flush();
        }
        previous.clear();
        frozen.reset();
        times["two_particle"] =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() -
            times["total"];
    }
    if (!probes.empty() || insertion) {
        std::vector<Prepared> operators;
        std::vector<std::string> names;
        for (const auto &probe : probes) {
            if (!probe.enabled)
                throw std::invalid_argument("dynamical probes must be enabled observables");
            operators.push_back(prepare(probe));
            names.push_back(probe.name);
        }
        if (insertion) {
            operators.push_back(std::move(*insertion));
            names.push_back(q.name);
        }
        PairPass pass{clusters, reduce};
        rooted_probe_response(prepared, operators, names, order, unpruned, out.ground, {}, false,
                              &stats, share ? &pass : nullptr, insertion.has_value(), target);
        if (insertion) {
            out.ground.transitions.pop_back();
            stats.transitions.pop_back();
        }
        if (share)
            times["two_particle_and_response"] =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() -
                times["total"];
    }
    if (higher || ising || target || coupled) {
        out.ground.certified_reference_clusters = stats.compact_solves;
        out.ground.full_reference_screens = stats.full_solves;
        out.ground.largest_wavefunction_entries = stats.largest_pair_history;
        if (out.ground.observable_from_reference_energy)
            for (std::size_t n = 1; n <= order; ++n)
                out.ground.expectation.c[n] = reference_observable_coefficient(
                    out.ground.reference_observable_factor, n, out.ground.energy.c[n]);
    }
    check_pairs(stats);
    out.ground.largest_cluster_states =
        std::max(out.ground.largest_cluster_states, stats.largest_states);
    times["total"] =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return out;
}
} // namespace glc
