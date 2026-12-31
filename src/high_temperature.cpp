#include "inventory_budget.hpp"
#include "exact_zero.hpp"
#include "glc/expansions.hpp"
#include "local_subsets.hpp"
#include "support_workspace.hpp"
#include "symmetry_internal.hpp"
#include "thermal_bicyclic.hpp"
#include "thermal_bridge_response.hpp"
#include "thermal_graph.hpp"
#include "thermal_leaf_bound.hpp"
#include "thermal_path.hpp"
#include "thermal_pendant.hpp"
#include "thermal_product.hpp"
#include "thermal_response.hpp"
#include "thermal_spin_flip.hpp"
#include "thermal_sum.hpp"
#include "thermal_timing.hpp"
#include "workspace.hpp"
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif
#include <cmath>
#include <exception>
#include <map>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
namespace glc {
namespace {
thermal_detail::BridgeResponses<Real> bridge_responses(const Prepared &p) {
    std::vector<int> axes;
    std::vector<Real> scale;
    for (std::size_t i = 0; i < p.spins.size(); ++i) {
        if (!exact_zero(p.onsite[i]))
            return {};
        const auto &q = p.q_onsite[i];
        for (int a = 0; a < 3; ++a) {
            const auto &spin = p.spins[i][a];
            const int col = a == 2 ? 0 : 1;
            if (spin.cols() <= col || spin(0, col) == Complex{})
                continue;
            Real c = (q(0, col) / spin(0, col)).real();
            if (std::isnormal(c) && exact_zero(q - c * spin)) {
                axes.push_back(a);
                scale.push_back(c);
                break;
            }
        }
        if (axes.size() != i + 1)
            return {};
    }
    std::vector<Real> factors;
    for (std::size_t i = 0; i < p.model->bonds.size(); ++i) {
        if (!exact_zero(p.q_bonds[i]))
            return {};
        const auto &bond = p.model->bonds[i];
        const auto &j = bond.exchange;
        const int a = axes[bond.a], b = axes[bond.b];
        for (int k = 0; k < 3; ++k)
            if ((k != a && j(k, b) != 0) || (k != b && j(a, k) != 0))
                return {};
        const Real factor = -j(a, b) / scale[bond.a] / scale[bond.b];
        if (j(a, b) != 0 && !std::isnormal(factor))
            return {};
        factors.push_back(factor);
    }
    return {p, std::move(factors)};
}
} // namespace
struct ThermalWeight {
    Series l0, l1, l2;
    std::vector<Series> derivatives{};
    Real forbidden_residual = 0, forbidden_relative_residual = 0;
    bool pendant_cycle = false, bicyclic = false, flip_reused = false, flip_split = false;
    std::size_t largest_block = 0, states = 0, components = 0, workspace = 0;
    bool analytic_prefix = false, bridge_response = false;
    Real prefix_residual = 0, prefix_relative_residual = 0;
};
static void finish_responses(ThermalResult &r, const thermal_detail::Batch &batch,
                             std::vector<Series> &responses, const std::vector<Series> &errors) {
    r.names = batch.names;
    const auto size = r.names.size();
    if (batch.field_order > 2) {
        Real factorial = 1;
        for (std::size_t k = 0; k < batch.count(); ++k) {
            factorial *= k + 1;
            r.field_derivatives.push_back(factorial * (responses[k] + errors[k]));
        }
        r.has_observable = true;
        r.expectation = r.field_derivatives[0].shifted(-1);
        r.susceptibility = r.field_derivatives[1].shifted(-1);
        responses[0] = r.expectation;
        responses[1] = r.susceptibility;
    } else {
        for (std::size_t k = 0; k < batch.count(); ++k)
            responses[k] = (responses[k] + errors[k]).shifted(-1);
    }
    r.expectations.assign(responses.begin(), responses.begin() + size);
    if (!batch.selected)
        r.susceptibilities.resize(size, std::vector<Series>(size));
    batch.each_pair([&](auto i, auto j, auto k) {
        if (batch.selected)
            r.selected_susceptibilities.emplace(std::make_pair(i, j), responses[k]);
        else
            r.susceptibilities[i][j] = r.susceptibilities[j][i] = responses[k];
    });
}

// A thermal series on induced supports needs at most N+1 vertices at
// power N. Without a marked bond a tree with N edges used once has an
// unmarked, traceless leaf. Onsite terms also consume a power of beta.
static ThermalResult graph_response(const Prepared &p, const thermal_detail::Batch &batch,
                                    std::size_t order, const Limits &limits, Progress progress) {
    using namespace thermal_detail;
    if (order > 23)
        throw std::invalid_argument("general abstract_graphs requires at most 23 vertices");
    bool marked_bond = false;
    for (std::size_t i = 0; i < p.terms.size(); ++i)
        marked_bond |= p.terms[i].sites.size() == 2 && !batch.sources[i].empty();
    const bool products = limits.thermal_products;
    if (products && order > Products::max_order)
        throw std::invalid_argument(
            "thermal_graph_kernel=products requires order <=12");
    auto start = Clock::now();
    topology::Catalogue cat(ThermalGraphModel(p, &batch.sources).lattice(),
                            int(order) + marked_bond, limits, progress);
    ThermalResult r;
    r.phase_seconds["enumeration"] = seconds_since(start);
    start = Clock::now();
    const std::size_t channels = batch.count();
    const auto bytes = sizeof(Series) + (order + 1) * sizeof(Real);
    detail::check_support(channels + 1, bytes, cat.available());
    const auto stride = (channels + 1) * bytes;
    const auto cap = limits.worker_batch_size ? limits.worker_batch_size
                                              : std::size_t(2 * limits.threads);
    const auto retained = products ? std::min(cat.nodes.size(), cap) : cat.nodes.size();
    detail::check_support(retained + 2, stride, cat.available());
    cat.charge((retained + 2) * stride);
    std::optional<TracePlan> rules;
    if (!products)
        rules.emplace(p, &batch, limits);
    std::vector<Trace> weights(products ? 0 : cat.nodes.size());
    std::vector<Series> sums(channels, Series(order)), errors = sums;
    Series log_z(order), correction(order);
    for (auto &a : p.model->atoms)
        log_z.c[0] += std::log(Real(a.twice_spin + 1));
    struct Job {
        std::size_t id, states = 0, placements = 0, children = 0;
        Real residual = 0;
        Products result;
        std::exception_ptr error;
    };
    auto solve = [&](Job &job) {
        auto &node = cat.nodes[job.id];
        if (products) {
#ifndef GLC_QUAD
            job.result = product_weight(p, batch, topology::internal(p, node.sites), node.sites,
                                        order, limits);
            cat.visit(node, [&](const auto &) { ++job.placements; });
            return;
#else
            throw std::invalid_argument("thermal products require floating arithmetic");
#endif
        }
        Basis basis(*p.model, node.sites, limits);
        detail::check_support(basis.size, 8 * sizeof(int), basis.support_bytes);
        job.states = basis.size;
        auto c = topology::internal(p, node.sites);
        WorkTimer timer(nullptr, &Work::assembly);
        auto &w = weights[job.id];
        w = trace(p, batch, *rules, c, basis, order, limits, timer);
        Real scale = topology::largest(w.log_z.c);
        for (auto &row : w.derivatives)
            scale = std::max(scale, topology::largest(row.c));
        cat.children(node, [&](const topology::Child &sub) {
            const auto &child = weights[sub.index];
            ++job.children;
            for (std::size_t n = 0; n <= order; ++n) {
                w.log_z.c[n] -= child.log_z.c[n];
                for (std::size_t i = 0; i < channels; ++i)
                    w.derivatives[i].c[n] -= child.derivatives[i].c[n];
            }
        });
        const auto low = node.sites.size() - 1;
        job.residual = topology::forbid_powers(w.log_z.c, low, scale);
        for (std::size_t i = 0; i < channels; ++i) {
            const auto degree = batch.field_order > 2 ? i + 1 : (i < batch.names.size() ? 1u : 2u);
            job.residual = std::max(
                job.residual,
                topology::forbid_powers(w.derivatives[i].c,
                                        marked_bond ? std::max(low, degree) : low + degree, scale));
        }
        cat.visit(node, [&](const auto &) { ++job.placements; });
    };
    auto emit = [&](Job &job, std::size_t id) {
        const auto &w = products ? job.result.weight : weights[id];
        if (!products || job.result.orderings)
            ++r.finite_traces;
        r.product_multisets += job.result.multisets;
        r.product_orderings += job.result.orderings;
        r.cluster_orbits += job.placements;
        r.enumeration.candidates += job.children;
        r.largest_cluster_states = std::max(r.largest_cluster_states, job.states);
        r.peak_dense_workspace = std::max(r.peak_dense_workspace, w.workspace);
        r.forbidden_weight_residual = std::max(r.forbidden_weight_residual, job.residual);
        for (std::size_t n = 0; n <= order; ++n) {
            add_compensated(log_z.c[n], correction.c[n], Real(job.placements) * w.log_z.c[n]);
            for (std::size_t i = 0; i < channels; ++i)
                add_compensated(sums[i].c[n], errors[i].c[n],
                                Real(job.placements) * w.derivatives[i].c[n]);
        }
    };
    topology::execute<Job>(
        cat, limits,
        [](auto id) {
            auto job = Job();
            job.id = id;
            return job;
        },
        solve, emit);
    r.worker_threads = cat.workers;
    r.clusters = cat.nodes.size();
    r.log_partition = log_z + correction;
    r.energy = Real(-1) * r.log_partition.derivative();
    r.heat_capacity = r.log_partition.derivative().derivative().shifted(2);
    r.entropy = r.log_partition + r.energy.shifted(1);
    finish_responses(r, batch, sums, errors);
    if (r.names.size() == 1) {
        r.has_observable = true;
        r.expectation = r.expectations.front();
        if (!r.susceptibilities.empty())
            r.susceptibility = r.susceptibilities.front().front();
    }
    r.phase_seconds["solve"] = seconds_since(start);
    return r;
}

ThermalResult high_temperature(const Model &m, const Observable &q, std::size_t order,
                               Limits limits, Progress progress, std::size_t field_order) {
    if (limits.abstract_graphs && !q.enabled && field_order == 2)
        return thermal_response(m, {}, order, limits, std::move(progress));
    if (field_order != 2 || limits.abstract_graphs) {
        if (!q.enabled)
            throw std::invalid_argument("field_order requires a thermal observable");
        auto source = q;
        if (source.name.empty())
            source.name = "observable";
        return thermal_response(m, {source}, order, limits, std::move(progress), field_order);
    }
    auto p = prepare_high_temperature(m, q);
    return thermal_detail::expand(p, nullptr, order, limits, std::move(progress));
}

ThermalResult thermal_detail::expand(const Prepared &p, const Batch *batch, std::size_t order,
                                     Limits limits, Progress progress) {
    const auto &m = *p.model;
    const auto expansion_start = Clock::now();
    if (limits.threads < 1 || limits.threads > 256)
        throw std::invalid_argument("threads must be in [1,256]");
    const auto dense_budget = limits.dense_bytes_per_worker();
    const bool profile = limits.thermal_profile;
    std::vector<Work> work(profile ? limits.threads : 0);
    auto row = [&](bool worker = false) -> Work * {
        if (!profile)
            return nullptr;
#ifdef GLC_HAVE_OPENMP
        if (worker)
            return &work[omp_get_thread_num()];
#else
        (void)worker;
#endif
        return &work.front();
    };
    double prepare_wall = 0, solve_wall = 0, publish_wall = 0;
    if (limits.require_site_certificate || limits.site_level_bound)
        throw std::invalid_argument("require_site_certificate and site_level_bound need Ising sites");
    if (order < 2)
        throw std::invalid_argument("high-temperature calculations require order >=2");
    const std::size_t field_order = batch ? batch->field_order : 2;
    if (field_order < 2 || field_order > order || (field_order > 2 && batch->names.size() != 1))
        throw std::invalid_argument(
            "field_order requires 2 <= field_order <= order and a single source above two");
    if (limits.thermal_products && (!limits.abstract_graphs || !batch || batch->local))
        throw std::invalid_argument("thermal products require quantum spin abstract_graphs");
    if (limits.abstract_graphs && batch && !batch->local)
        return graph_response(p, *batch, order, limits, std::move(progress));
    const auto channels = batch ? batch->count() : 0;
    const auto source_degree = batch && batch->selected && batch->selected->empty()
                                   ? std::size_t{1} : field_order;
    const auto cache_bytes = (3 + channels) * (order + 1) * sizeof(Real);
    if (batch) {
        // Only the spin backend can use exchange path/cycle contractions.
        // The analytic paths return only the two-source response.
        limits.thermal_path_weights &= !batch->local && field_order == 2;
        limits.thermal_known_prefixes = false;
        limits.thermal_spin_flip = false;
    }
    std::vector<ThermalPrefixTerm> metadata;
    if (limits.thermal_exact_zeros && limits.thermal_order_bound_zeros)
        metadata = thermal_metadata(p);
    // Cancellation is checked in the energy units of the cluster. Precompute
    // the largest matrix element once per interaction, outside the worker loop.
    std::vector<Real> term_energy;
    if (limits.thermal_exact_zeros || (limits.thermal_path_weights && limits.thermal_known_prefixes))
        for (const auto &term : p.terms)
            term_energy.push_back(term.h.cwiseAbs().maxCoeff());
    auto minimum = [&](const Cluster &c) {
        if (!batch || !batch->local)
            return thermal_minimum_order(p, c, source_degree);
        // Generic block interactions need not be bilinear in a spin.
        const auto sources = std::count_if(c.begin(), c.end(), [&](Instance i) {
            return exact_zero(p.terms[i.term].h);
        });
        return std::size_t(sources) > source_degree ? std::numeric_limits<std::size_t>::max() : c.size();
    };
    TracePlan trace_plan(p, batch, limits);
    SymmetryInfo symmetry;
    SymmetryStats symmetry_stats;
    if (limits.use_symmetry) {
        symmetry = plan(p, batch, trace_plan, limits);
        symmetry_stats.candidates = symmetry.candidates;
        symmetry_stats.operations = symmetry.operations.size();
    }
    if (batch && limits.symmetry && limits.symmetry->inspect_only)
        return ThermalResult();
    const bool use_orbits =
        limits.use_symmetry && limits.thermal_orbits && symmetry.operations.size() > 1;
    const auto started = Clock::now();
    EnumerationStats enumeration;
    auto clusters = enumerate_clusters(p, order, limits, progress, false, false,
                                       use_orbits ? &symmetry : nullptr, {},
                                       {.stats = &enumeration, .field_order = source_degree});
    const double enumeration_seconds = seconds_since(started);
    auto multiplicity = [&](const Cluster &c) -> std::size_t {
        if (!use_orbits)
            return 1;
        std::set<Cluster> images;
        for (const auto &operation : symmetry.operations)
            images.insert(canonicalize(p, transform_cluster(operation, c)).terms);
        return images.size();
    };
    std::vector<Series> responses(channels, Series(order)), errors(channels, Series(order));
    Series total(order), source1(order), source2(order);
    Series total_correction(order), source1_correction(order), source2_correction(order);
    Real forbidden_residual = 0, forbidden_relative_residual = 0;
    auto add_series = [&](Series &sum, Series &correction, const Series &value, Real count) {
        for (std::size_t n = 0; n <= order; ++n) {
            const Real x = count * value.c[n];
            if (!limits.thermal_compensated_sums) {
                sum.c[n] += x;
                continue;
            }
            add_compensated(sum.c[n], correction.c[n], x);
        }
    };
    std::size_t pendant_cycle_embeddings = 0, bicyclic_embeddings = 0;
    std::size_t flip_reused_embeddings = 0, flip_split_embeddings = 0, largest_block = 0;
    std::size_t prefix_embeddings = 0;
    Real prefix_residual = 0, prefix_relative_residual = 0;
    auto accumulate = [&](const ThermalWeight &w, std::size_t count) {
        if (w.pendant_cycle) pendant_cycle_embeddings += count;
        if (w.bicyclic) bicyclic_embeddings += count;
        if (w.flip_reused) flip_reused_embeddings += count;
        if (w.flip_split) flip_split_embeddings += count;
        largest_block = std::max(largest_block, w.largest_block);
        if (w.analytic_prefix) prefix_embeddings += count;
        prefix_residual = std::max(prefix_residual, w.prefix_residual);
        prefix_relative_residual = std::max(prefix_relative_residual, w.prefix_relative_residual);
        add_series(total, total_correction, w.l0, count);
        if (!batch) {
            add_series(source1, source1_correction, w.l1, count);
            add_series(source2, source2_correction, w.l2, count);
        }
        for (std::size_t i = 0; i < w.derivatives.size(); ++i)
            add_series(responses[i], errors[i], w.derivatives[i], count);
        forbidden_residual = std::max(forbidden_residual, w.forbidden_residual);
        forbidden_relative_residual =
            std::max(forbidden_relative_residual, w.forbidden_relative_residual);
    };
    for (const auto &a : m.atoms)
        total.c[0] += std::log(Real(a.twice_spin + 1));
    KernelCache<ThermalWeight> cache(limits.kernel_cache_bytes);
    ThermalGraphModel graph_model(p, batch ? &batch->sources : nullptr);
    auto kernel = [&](const Basis &basis, const auto &hamiltonian, const auto &source,
                      bool odd_trace, bool reversal) {
        KernelKey key;
        if (!batch && cache.enabled() && !limits.thermal_graphs) {
            key = kernel_key({Real(odd_trace), Real(reversal)}, hamiltonian, source);
            if (auto saved = cache.find(key))
                return *saved;
        }
        const int dimension = basis.size;
        bool flip_reused = false, flip_split = false;
        std::size_t kernel_largest_block = 0;
        std::vector<int> parent(dimension);
        std::iota(parent.begin(), parent.end(), 0);
        auto root = [&](int i) {
            while (parent[i] != i) {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            return i;
        };
        if (limits.sector_blocks) {
            // The union of both operators defines exact invariant components.
            // Traverse sparse entries before allocating any dense many-spin matrix.
            if constexpr (std::is_same_v<std::decay_t<decltype(hamiltonian)>, Sparse>) {
                for (const Sparse *op : {&hamiltonian, &source})
                    for (int col = 0; col < op->outerSize(); ++col)
                        for (Sparse::InnerIterator entry(*op, col); entry; ++entry)
                            if (entry.row() != entry.col() && entry.value() != Complex{})
                                parent[root(entry.row())] = root(entry.col());
            } else {
                for (int i = 0; i < dimension; ++i)
                    for (int j = 0; j < i; ++j)
                        if (hamiltonian(i, j) != Complex{} || source(i, j) != Complex{})
                            parent[root(i)] = root(j);
            }
        } else
            std::fill(parent.begin(), parent.end(), 0);
        std::map<int, std::vector<int>> components;
        for (int i = 0; i < dimension; ++i)
            components[root(i)].push_back(i);
        // An odd source can connect opposite sectors. Skip only the first
        // derivative of the full trace, retaining every second-order term.
        Series z0(order, 1), z1(order), z2(order);
        const bool compensate = limits.thermal_compensated_sums && components.size() > 1;
        TraceCorrection<> e0(order, compensate), e1(order, compensate), e2(order, compensate);
        std::vector<int> local_index(dimension, -1);
        for (const auto &[label, indices] : components) {
            const int partner = reversal ? root(dimension - 1 - indices.front()) : label;
            if (partner < label) continue;
            const int copies = partner == label ? 1 : 2;
            flip_reused = flip_reused || copies == 2;
            const int size = indices.size();
            Sparse h(size, size), a(size, size);
            if constexpr (std::is_same_v<std::decay_t<decltype(hamiltonian)>, Sparse>) {
                for (int i = 0; i < size; ++i)
                    local_index[indices[i]] = i;
                auto restrict_operator = [&](const Sparse &op, Real scale) {
                    std::vector<Eigen::Triplet<Complex>> entries;
                    for (int col = 0; col < size; ++col)
                        for (Sparse::InnerIterator entry(op, indices[col]); entry; ++entry) {
                            int row = local_index[entry.row()];
                            if (row < 0)
                                throw std::logic_error("operator couples distinct thermal sectors");
                            entries.emplace_back(row, col, scale * entry.value());
                        }
                    Sparse block(size, size);
                    block.setFromTriplets(entries.begin(), entries.end());
                    block.prune([](int, int, Complex value) { return value != Complex{}; });
                    return block;
                };
                h = restrict_operator(hamiltonian, 1);
                a = restrict_operator(source, -1);
                for (int i : indices)
                    local_index[i] = -1;
            } else {
                // Retain the original full-matrix path when sector_blocks=false,
                // providing an independent assembly check for the sparse path.
                Matrix block_h(size, size), block_source(size, size);
                for (int i = 0; i < size; ++i)
                    for (int j = 0; j < size; ++j) {
                        block_h(i, j) = hamiltonian(indices[i], indices[j]);
                        block_source(i, j) = source(indices[i], indices[j]);
                    }
                h = exact_sparse(block_h);
                a = exact_sparse(-block_source);
            }
            auto evaluate_sector = [&]<class Scalar>(const Eigen::SparseMatrix<Scalar> &h,
                                                     const Eigen::SparseMatrix<Scalar> &a) {
                const int size = h.rows();
                if (!size) return;
                kernel_largest_block = std::max(kernel_largest_block, std::size_t(size));
                const Real trace_dimension = Real(dimension) / copies;
                using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
                const bool has_source = a.nonZeros() != 0;
                const Scalar scalar = a.coeff(0, 0);
                auto scalar_moments = [&](const Series &sector_z) {
                    // A=cI in this sector. Multiply by exp(-beta*s*c).
                    const Real c = checked_real(scalar, "scalar thermal source");
                    for (std::size_t n = 1; n <= order; ++n) {
                        if (!odd_trace)
                            e1.add(z1.c, n, -c * sector_z.c[n - 1]);
                        if (n >= 2)
                            e2.add(z2.c, n, (c * c / 2) * sector_z.c[n - 2]);
                    }
                };
                bool scalar_source = limits.thermal_scalar_sources;
                if (scalar_source) {
                    for (int col = 0; col < size && scalar_source; ++col) {
                        if (a.coeff(col, col) != scalar)
                            scalar_source = false;
                        for (typename Eigen::SparseMatrix<Scalar>::InnerIterator entry(a, col);
                             entry; ++entry)
                            if (entry.row() != col && entry.value() != Scalar{})
                                scalar_source = false;
                    }
                }
                // A scalar source needs only two adjacent powers. Allow scratch
                // for the full recurrence when a response matrix also evolves.
                const bool general_source = has_source && !scalar_source;
                std::size_t buffers = general_source ? (limits.thermal_half_powers ? 4 : 6) : 2;
                // In the dense comparison path the two original operators
                // remain live throughout the calculation.
                const auto resident = limits.sector_blocks ? 0 : 2 * sizeof(Complex);
                local_detail::square_workspace(size, buffers * sizeof(Scalar) + resident,
                                               dense_budget, "thermal sector");
                if (limits.thermal_half_powers) {
                    // Trace moments need powers only through ceil(N/2).
                    // P_k=H^k, F_k=d(H+sA)^k/ds, B_k=A P_k. Cyclicity
                    // and Hermiticity recover both source coefficients from
                    // neighboring powers using O(d^2) trace contractions.
                    Dense previous = Dense::Identity(size, size), derivative_previous,
                          source_previous;
                    if (general_source) {
                        derivative_previous = Dense::Zero(size, size);
                        source_previous = Dense(a);
                    }
                    std::vector<Real> factor(order + 1, 1);
                    for (std::size_t n = 1; n <= order; ++n)
                        factor[n] = -factor[n - 1] / n;
                    Series sector_z(order, Real(size) / trace_dimension);
                    auto trace_pair = [](const Dense &left, const Dense &right) -> Scalar {
                        // Every right operand is a Hermitian power or its derivative.
                        // Frobenius contraction keeps both traversals contiguous.
                        return left.cwiseProduct(right.conjugate()).sum();
                    };
                    auto real_pair = [&](const Dense &left, const Dense &right,
                                         const char *context) {
                        return thermal_detail::real_contraction(trace_pair(left, right), left,
                                                                right, context);
                    };
                    Dense current(size, size);
                    for (std::size_t k = 1; 2 * k - 1 <= order; ++k) {
                        if (k == 1)
                            current = h; // H times the identity
                        else
                            advance_power(h, previous, current);
                        const std::size_t odd = 2 * k - 1;
                        sector_z.c[odd] = factor[odd] *
                                          real_pair(previous, current, "odd half-power trace") /
                                          trace_dimension;
                        e0.add(z0.c, odd, sector_z.c[odd]);
                        if (general_source) {
                            if (!odd_trace)
                                e1.add(z1.c, odd,
                                       factor[odd] * odd *
                                           real_pair(source_previous, previous,
                                                     "odd half-power source trace") /
                                           trace_dimension);
                            e2.add(z2.c, odd,
                                   factor[odd] * odd *
                                       std::real(trace_pair(source_previous, derivative_previous)) /
                                       trace_dimension);
                        }
                        const std::size_t even = 2 * k;
                        if (even <= order) {
                            sector_z.c[even] = factor[even] * current.squaredNorm() / trace_dimension;
                            e0.add(z0.c, even, sector_z.c[even]);
                            if (general_source) {
                                if (!odd_trace)
                                    e1.add(z1.c, even,
                                           factor[even] * even *
                                               real_pair(source_previous, current,
                                                         "even half-power source trace") /
                                               trace_dimension);
                                // P_(k-1) is no longer needed. Reuse its buffer
                                // for F_k, then the old A P_(k-1) buffer for A P_k.
                                if (k == 1)
                                    previous = source_previous; // F_0 = 0
                                else {
                                    advance_power(h, derivative_previous, previous);
                                    previous += source_previous;
                                }
                                const Real first_part =
                                    std::real(trace_pair(source_previous, previous));
                                source_previous.noalias() = a * current;
                                const Real second_part =
                                    std::real(trace_pair(source_previous, derivative_previous));
                                e2.add(z2.c, even,
                                       factor[even] * (Real(even) / 2) *
                                           (first_part + second_part) / trace_dimension);
                                derivative_previous.swap(previous);
                            }
                        }
                        previous.swap(current);
                    }
                    if (has_source && scalar_source)
                        scalar_moments(sector_z);
                    return;
                }
                Dense power = Dense::Identity(size, size), first;
                if (has_source && !scalar_source)
                    first = Dense::Zero(size, size);
                Series sector_z(order, Real(size) / trace_dimension);
                auto trace_product = [](const Eigen::SparseMatrix<Scalar> &a, const Dense &b) {
                    Scalar value = 0;
                    for (int col = 0; col < a.outerSize(); ++col)
                        for (typename Eigen::SparseMatrix<Scalar>::InnerIterator entry(a, col);
                             entry; ++entry)
                            value += entry.value() * b(entry.col(), entry.row());
                    return value;
                };
                Real factor = 1;
                for (std::size_t n = 1; n <= order; ++n) {
                    factor *= -Real(1) / n;
                    if (has_source && !scalar_source) {
                        // Cyclicity: Tr[(H+sA)^n]_{s}=n Tr[A H^(n-1)],
                        // and its s^2 coefficient is n/2 Tr[A first_(n-1)].
                        // This retains noncommuting response without a second matrix.
                        if (!odd_trace)
                            e1.add(z1.c, n,
                                   factor * n *
                                       thermal_detail::real_contraction(trace_product(a, power), a,
                                                                        power, "source trace") /
                                       trace_dimension);
                        e2.add(z2.c, n,
                               factor * (Real(n) / 2) *
                                   thermal_detail::real_contraction(trace_product(a, first), a,
                                                                    first, "second source trace") /
                                   trace_dimension);
                        if (n < order)
                            first = Dense(h * first + a * power);
                    }
                    power = Dense(h * power);
                    sector_z.c[n] =
                        factor *
                        thermal_detail::real_trace(power.trace(), power.diagonal().cwiseAbs().sum(),
                                                   "trace moment") /
                        trace_dimension;
                    e0.add(z0.c, n, sector_z.c[n]);
                }
                if (has_source && scalar_source)
                    scalar_moments(sector_z);
            };
            auto evaluate_block = [&](const Sparse &block_h, const Sparse &block_a) {
                bool real = limits.thermal_real_arithmetic;
                if (real)
                    for (const Sparse *op : {&block_h, &block_a})
                        for (int col = 0; col < op->outerSize(); ++col)
                            for (Sparse::InnerIterator entry(*op, col); entry; ++entry)
                                if (entry.value().imag() != 0) real = false;
                if (real) {
                    Eigen::SparseMatrix<Real> real_h = block_h.real(), real_a = block_a.real();
                    evaluate_sector(real_h, real_a);
                } else evaluate_sector(block_h, block_a);
            };
            if (reversal && partner == label && size > 1) {
                for (int i = 0; i < size; ++i)
                    if (indices[size - 1 - i] != dimension - 1 - indices[i])
                        throw std::logic_error("spin reversal does not preserve thermal component");
                auto blocks_h = thermal_reversal_blocks(h), blocks_a = thermal_reversal_blocks(a);
                flip_split = true;
                for (int parity = 0; parity < 2; ++parity)
                    evaluate_block(blocks_h[parity], blocks_a[parity]);
            } else evaluate_block(h, a);
        }
        e0.finish(z0.c);
        e1.finish(z1.c);
        e2.finish(z2.c);
        ThermalWeight w{logarithm(z0), z1 / z0, z2 / z0 - Real(0.5) * ((z1 / z0) * (z1 / z0))};
        w.flip_reused = flip_reused; w.flip_split = flip_split;
        w.largest_block = kernel_largest_block;
        if (!batch && cache.enabled() && !limits.thermal_graphs)
            cache.insert(std::move(key), w, cache_bytes);
        return w;
    };
    std::size_t pruned = 0, embeddings = 0;
    std::size_t worker_batches = 0, largest_worker_batch = 0, batched_kernels = 0,
                cluster_batch_limit = 0;
    std::map<Cluster, ThermalWeight> weights;
    detail::inventory_budget inventory{limits.max_support_workspace_bytes};
    inventory.clusters(clusters);
    // Missing subcluster entries already contribute zero during subtraction.
    // The legacy translation/symmetry reuse path expects explicit representatives,
    // so retain its complete map. No tolerance is used to omit a weight.
    const bool sparse_weights = limits.thermal_sparse_weights &&
                                (use_orbits || !limits.use_symmetry);
    std::size_t omitted_zero_weights = 0;
    auto store_weight = [&](const Cluster &c, const ThermalWeight &w) {
        const bool zero = sparse_weights &&
                          std::all_of(w.l0.c.begin(), w.l0.c.end(), [](Real x) { return x == 0; }) &&
                          std::all_of(w.l1.c.begin(), w.l1.c.end(), [](Real x) { return x == 0; }) &&
                          std::all_of(w.l2.c.begin(), w.l2.c.end(), [](Real x) { return x == 0; }) &&
                          std::all_of(w.derivatives.begin(), w.derivatives.end(), [](const Series &s) {
                              return std::all_of(s.c.begin(), s.c.end(), [](Real x) { return x == 0; });
                          });
        if (zero)
            ++omitted_zero_weights;
        else {
            // Only retained weights own a second key and coefficient arrays.
            inventory.key(weights, c);
            inventory.payload(w.l0);
            inventory.payload(w.l1);
            inventory.payload(w.l2);
            inventory.payload(w.derivatives);
            weights.emplace(c, w);
        }
    };
    std::size_t bridge_kernels = 0;
    std::size_t traces = 0, largest_states = 0, max_components = 0, peak = 0, batch_peak = 0;
    auto account = [&](const ThermalWeight &w) {
        bridge_kernels += w.bridge_response;
        traces += w.states != 0;
        largest_states = std::max(largest_states, w.states);
        max_components = std::max(max_components, w.components);
        peak = std::max(peak, w.workspace);
    };
    // The support graph is sufficient for the thermal trace. Keep the
    // exhaustive route for inventories with additional diagonal links.
    const bool connected = limits.thermal_connected_subsets &&
        std::none_of(p.diagonal_links.begin(), p.diagonal_links.end(), [](bool x) { return x; });
    const auto bridges = !batch && p.has_observable && limits.thermal_path_weights &&
                                 limits.selection_rules && limits.thermal_bridge_responses
                             ? bridge_responses(p)
                             : BridgeResponses<Real>{};
    auto solve = [&](const Cluster &c, Work *stats) {
        WorkTimer timer(stats, &Work::analytic);
        if (limits.thermal_path_weights) {
            if (limits.thermal_bicyclic_weights)
                if (auto bicyclic = thermal_bicyclic_series(p, c, order)) {
                    ThermalWeight w{std::move(*bicyclic), Series(order), Series(order)};
                    w.bicyclic = true;
                    return w;
                }
            if (limits.thermal_pendant_cycle_weights)
                if (auto pendant = thermal_pendant_cycle_series(p, c, order)) {
                    ThermalWeight w{std::move(*pendant), Series(order), Series(order)};
                    w.pendant_cycle = true;
                    return w;
                }
            if (batch) {
                if (auto result = thermal_detail::path(p, *batch, c, order,
                                                        limits.thermal_next_path_weights)) {
                    ThermalWeight w{Series(order), Series(order), Series(order)};
                    w.derivatives = std::move(*result);
                    return w;
                }
            } else if (auto path = thermal_path_series(p, c, order, limits.thermal_next_path_weights)) {
                ThermalWeight w{Series(order), Series(order), std::move(*path)};
                return w;
            }
            if (auto cycle = thermal_cycle_series(p, c, order, limits.thermal_next_cycle_weights)) {
                ThermalWeight w{std::move(*cycle), Series(order), Series(order)};
                return w;
            }
        }
        auto lookup = [&](Cluster sub) {
            auto key = canonicalize(p, std::move(sub)).terms;
            if (use_orbits)
                key = canonicalize_symmetry(p, key, symmetry).cluster;
            const auto &published = std::as_const(weights);
            auto it = published.find(key);
            // Pruned and omitted zero weights have no retained contribution.
            return it == published.end() ? std::vector<Real>(order + 1) : it->second.l2.c;
        };
        if (auto response = bridges.reduce(p, c, order, lookup)) {
            ThermalWeight w{Series(order), Series(order), Series(order)};
            w.l2.c = std::move(*response);
            w.bridge_response = true;
            return w;
        }
        timer.next(&Work::assembly);
        Basis basis(m, cluster_sites(p, c), limits);
        // Component labels, local indices, row lists and sparse outer offsets.
        detail::check_support(basis.size, 8 * sizeof(int), basis.support_bytes);
        ThermalWeight w;
        // Source-free spin supports retain the optimized scalar trace. Every
        // subset is also source-free, so their derivative vectors stay empty.
        if (batch && (batch->local || std::any_of(c.begin(), c.end(), [&](Instance i) {
                return !batch->sources[i.term].empty();
            }))) {
            auto values =
                thermal_detail::trace(p, *batch, trace_plan, c, basis, order, limits, timer);
            w.l0 = std::move(values.log_z);
            w.derivatives = std::move(values.derivatives);
            w.largest_block = values.largest_block;
            w.components = values.components;
            w.workspace = values.workspace;
        } else {
            const auto [odd_trace, reversal] = trace_plan.scalar(c);
            auto evaluate = [&](const auto &h, const auto &q) {
                timer.next(&Work::trace);
                return kernel(basis, h, q, odd_trace, reversal);
            };
            // cluster_operator itself materializes a full matrix, before
            // kernel() can inspect any symmetry sectors. Include both inputs,
            // the two restricted copies and the largest power recurrence.
            if (!limits.sector_blocks)
                local_detail::square_workspace(basis.size, 8 * sizeof(Complex), dense_budget,
                                               "full thermal assembly");
            w = limits.sector_blocks ? evaluate(sparse_cluster_operator(p, c, basis),
                                                sparse_cluster_operator(p, c, basis, true))
                                     : evaluate(cluster_operator(p, c, basis),
                                                cluster_operator(p, c, basis, true));
        }
        timer.next(&Work::subtraction);
        w.states = basis.size;
        const auto raw_derivatives = limits.thermal_exact_zeros ? w.derivatives : std::vector<Series>{};
        std::array<std::vector<Real>, 3> raw;
        if (limits.thermal_exact_zeros || (limits.thermal_path_weights && limits.thermal_known_prefixes))
            raw = {w.l0.c, w.l1.c, w.l2.c};
        auto subtract = [](Series &a, const Series &b) {
            if (a.c.size() > b.c.size())
                a.c.resize(b.c.size());
            for (std::size_t n = 0; n < a.c.size(); ++n)
                a.c[n] -= b.c[n];
        };
        for (auto &sub : connected ? local_detail::local_children(p, c) : proper_subsets(c)) {
            auto key = canonicalize(p, std::move(sub)).terms;
            if (use_orbits)
                key = canonicalize_symmetry(p, key, symmetry).cluster;
            auto it = weights.find(key);
            if (it != weights.end()) {
                subtract(w.l0, it->second.l0);
                if (!batch) {
                    subtract(w.l1, it->second.l1);
                    subtract(w.l2, it->second.l2);
                }
                for (std::size_t k = 0; k < it->second.derivatives.size(); ++k)
                    subtract(w.derivatives[k], it->second.derivatives[k]);
            }
        }
        timer.next(&Work::cleanup);
        Real unit = 1;
        if (!term_energy.empty())
            for (auto instance : c)
                unit = std::max(unit, term_energy[instance.term]);
        // A coefficient with p source insertions contains n-p factors of H.
        // Use the same scale for both forbidden powers and analytic prefixes.
        auto relative_error = [&](Real residual, Real before, std::size_t n, std::size_t power) {
            Real scale = 1;
            if (unit > 1 && residual != 0)
                for (auto k = power; k < n; ++k)
                    scale *= unit;
            scale += std::abs(before);
            if (!std::isfinite(scale) || !std::isfinite(residual))
                throw std::runtime_error("nonfinite thermal cancellation check");
            return residual / scale;
        };
        if (limits.thermal_exact_zeros) {
            const auto minimum_order =
                limits.thermal_order_bound_zeros
                    ? std::max(minimum(c), thermal_reduced_minimum(p, c, metadata))
                    : c.size();
            std::size_t source_only = 0;
            for (auto instance : c)
                source_only += exact_zero(p.terms[instance.term].h);
            auto clean = [&](Series &s, const std::vector<Real> &before, std::size_t power) {
                for (std::size_t n = 0; n <= order; ++n)
                    if (n < minimum_order || n < power || power < source_only) {
                        const Real residual = std::abs(s.c[n]);
                        const Real relative = relative_error(residual, before[n], n, power);
                        w.forbidden_residual = std::max(w.forbidden_residual, residual);
                        w.forbidden_relative_residual =
                            std::max(w.forbidden_relative_residual, relative);
                        if (relative > 1e-9L)
                            throw std::runtime_error("thermal linked-cluster cancellation failed");
                        s.c[n] = 0;
                    }
            };
            clean(w.l0, raw[0], 0);
            if (!batch) {
                clean(w.l1, raw[1], 1);
                clean(w.l2, raw[2], 2);
            } else
                for (std::size_t k = 0; k < w.derivatives.size(); ++k)
                    clean(w.derivatives[k], raw_derivatives[k].c,
                          field_order > 2 ? k + 1 : (k < batch->names.size() ? 1 : 2));
        }
        if (limits.thermal_path_weights && limits.thermal_known_prefixes) {
            auto apply = [&](const Series &prefix, Series &target, std::size_t source_power) {
                for (std::size_t n = 0; n <= prefix.order(); ++n) {
                    const Real residual = std::abs(target.c[n] - prefix.c[n]);
                    const Real relative =
                        relative_error(residual, raw[source_power][n], n, source_power);
                    w.prefix_residual = std::max(w.prefix_residual, residual);
                    w.prefix_relative_residual = std::max(w.prefix_relative_residual, relative);
                    if (relative > 1e-9L)
                        throw std::runtime_error("thermal analytic-prefix cancellation failed");
                    target.c[n] = prefix.c[n];
                }
                w.analytic_prefix = true;
            };
            // Keep proved low-order reduced weights even when later powers
            // require a finite matrix. No reference-table data enter here.
            for (std::size_t n = std::min(order, c.size() + 1);; --n) {
                bool found = false;
                if (limits.thermal_bicyclic_weights)
                    if (auto prefix = thermal_bicyclic_series(p, c, n)) {
                        apply(*prefix, w.l0, 0); found = true;
                    }
                if (!found && limits.thermal_pendant_cycle_weights)
                    if (auto prefix = thermal_pendant_cycle_series(p, c, n)) {
                        apply(*prefix, w.l0, 0); found = true;
                    }
                if (!found)
                    if (auto prefix = thermal_path_series(p, c, n, limits.thermal_next_path_weights)) {
                        apply(*prefix, w.l2, 2); found = true;
                    }
                if (!found)
                    if (auto prefix = thermal_cycle_series(p, c, n, limits.thermal_next_cycle_weights)) {
                        apply(*prefix, w.l0, 0); found = true;
                    }
                if (found || n == c.size()) break;
            }
        }
        return w;
    };
#ifndef GLC_HAVE_OPENMP
    if (limits.threads > 1)
        throw std::invalid_argument("this build has no OpenMP support");
#endif
    const bool parallel = limits.threads > 1 && limits.thermal_graphs && cache.enabled() &&
                          (use_orbits || !limits.use_symmetry);
    auto count_images = [&](const Cluster &c, Work *stats) {
        WorkTimer timer(stats, &Work::multiplicity);
        return multiplicity(c);
    };
    auto skip = [&](const Cluster &c, Work *stats) {
        WorkTimer timer(stats, &Work::selection);
        return limits.selection_rules && minimum(c) > order;
    };
    auto graph_key_for = [&](const Cluster &c, Work *stats) {
        WorkTimer timer(stats, &Work::graph);
        return graph_model(c, cluster_sites(p, c));
    };
    const auto loop_start = Clock::now();
    if (parallel) {
        struct Job {
            const Cluster *cluster;
            KernelKey key;
            ThermalWeight weight;
            std::exception_ptr error;
        };
        struct Pending {
            const Cluster *cluster = nullptr;
            std::size_t count = 0;
            const ThermalWeight *saved = nullptr;
            int job = -1;
            KernelKey key;
            std::exception_ptr error;
        };
        // Batches contain one interaction count. All proper subset weights
        // are complete before workers read the map; publication stays serial.
        if (limits.worker_batch_size > 65536)
            throw std::invalid_argument(
                "worker_batch_size must be <=65536 (zero selects automatic)");
        // A cluster can be pruned or a cache hit, so most batches contain
        // far fewer independent solves than input representatives. Bound the
        // automatic increase by an estimate for two keys and one weight per
        // representative. Explicit worker_batch_size always wins.
        const std::size_t key_size = 1 + (order + 1) * (order + 2) / 2; // at most order+1 sites
        const auto bytes = 2 * key_size * sizeof(Real) + cache_bytes + 512;
        const auto automatic = std::clamp<std::size_t>(
            (32u << 20) / bytes, 64 * limits.threads, std::min(16384, 512 * limits.threads));
        const auto batch_size = limits.worker_batch_size ? limits.worker_batch_size : automatic;
        cluster_batch_limit = batch_size;
        const ThermalWeight zero{Series(order), Series(order), Series(order)};
        for (std::size_t begin = 0; begin < clusters.size();) {
            std::size_t end = begin;
            while (end < clusters.size() && end < begin + batch_size &&
                   clusters[end].size() == clusters[begin].size())
                ++end;
            auto phase = profile ? Clock::now() : Clock::time_point{};
            std::vector<Job> jobs;
            std::vector<Pending> pending(end - begin);
            // No cache writes or statistics updates until every read is
            // complete. Each slot corresponds to one input representative.
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic, 8) num_threads(limits.threads) \
    if(limits.thermal_parallel_prepare && pending.size() >= 64)
#endif
            for (std::size_t i = 0; i < pending.size(); ++i) {
                auto &item = pending[i];
                try {
                    const auto &c = clusters[begin + i];
                    auto *stats = row(true);
                    item.cluster = &c;
                    item.count = count_images(c, stats);
                    if (!skip(c, stats)) {
                        auto key = graph_key_for(c, stats);
                        item.saved = cache.peek(key);
                        if (!item.saved)
                            item.key = std::move(key);
                    }
                } catch (...) {
                    item.error = std::current_exception();
                }
            }
            // Keep the first embedding, cache admission and summation in
            // serial order, even when the cache fills partway through a level.
            std::unordered_map<KernelKey, int, KernelHash> scheduled;
            for (auto &item : pending) {
                if (item.error)
                    std::rethrow_exception(item.error);
                embeddings += item.count;
                if (use_orbits)
                    symmetry_stats.clusters_reused += item.count - 1;
                if (item.saved) {
                    ++cache.stats.hits;
                } else if (item.key.empty()) {
                    pruned += item.count;
                } else {
                    auto [at, added] = scheduled.emplace(item.key, jobs.size());
                    item.job = at->second;
                    if (added) {
                        ++cache.stats.misses;
                        jobs.push_back({item.cluster, std::move(item.key), zero, {}});
                    } else {
                        ++cache.stats.hits;
                    }
                }
            }
            worker_batches += !jobs.empty();
            largest_worker_batch = std::max(largest_worker_batch, jobs.size());
            batched_kernels += jobs.size();
            if (profile) {
                prepare_wall += seconds_since(phase);
                phase = Clock::now();
            }
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(limits.threads)
#endif
            for (std::size_t i = 0; i < jobs.size(); ++i)
                try {
                    jobs[i].weight = solve(*jobs[i].cluster, row(true));
                } catch (...) {
                    jobs[i].error = std::current_exception();
                }
            if (profile) {
                solve_wall += seconds_since(phase);
                phase = Clock::now();
            }
            std::size_t batch_max = 0;
            for (auto &job : jobs) {
                if (job.error)
                    std::rethrow_exception(job.error);
                account(job.weight);
                batch_max = std::max(batch_max, job.weight.workspace);
                cache.insert(std::move(job.key), job.weight, cache_bytes);
            }
            batch_peak = std::max(batch_peak, batch_max *
                                  std::min(jobs.size(), std::size_t(limits.threads)));
            for (const auto &item : pending) {
                if (item.job < 0 && !item.saved && sparse_weights) {
                    ++omitted_zero_weights;
                    continue;
                }
                const auto &w = item.saved      ? *item.saved
                                : item.job >= 0 ? jobs[item.job].weight
                                                : zero;
                accumulate(w, item.count);
                store_weight(*item.cluster, w);
            }
            if (profile)
                publish_wall += seconds_since(phase);
            begin = end;
        }
    } else
        for (const auto &c : clusters) {
            const std::size_t count = count_images(c, row());
            embeddings += count;
            if (use_orbits)
                symmetry_stats.clusters_reused += count - 1;
            if (skip(c, row())) {
                store_weight(c, ThermalWeight{Series(order), Series(order), Series(order)});
                pruned += count;
                continue;
            }
            if (limits.use_symmetry && !use_orbits) {
                auto representative = canonicalize_symmetry(p, c, symmetry);
                if (representative.cluster != c) {
                    auto it = weights.find(representative.cluster);
                    if (it == weights.end())
                        throw std::logic_error(
                            "symmetry representative missing from cluster enumeration");
                    const auto &w = it->second;
                    accumulate(w, count);
                    store_weight(c, w);
                    ++symmetry_stats.clusters_reused;
                    continue;
                }
            }
            KernelKey graph_key;
            if (limits.thermal_graphs && cache.enabled()) {
                graph_key = graph_key_for(c, row());
                if (const auto *saved = cache.find(graph_key)) {
                    accumulate(*saved, count);
                    store_weight(c, *saved);
                    continue;
                }
            }
            const auto start = profile ? Clock::now() : Clock::time_point{};
            ThermalWeight w = solve(c, row());
            if (profile)
                solve_wall += seconds_since(start);
            account(w);
            if (limits.thermal_graphs && cache.enabled())
                cache.insert(std::move(graph_key), w, cache_bytes);
            accumulate(w, count);
            store_weight(c, w);
        }
    const double loop_wall = seconds_since(loop_start);
    total = total + total_correction;
    source1 = source1 + source1_correction;
    source2 = source2 + source2_correction;
    ThermalResult r;
    r.pendant_cycle_embeddings = pendant_cycle_embeddings;
    r.bicyclic_embeddings = bicyclic_embeddings;
    r.bridge_response_kernels = bridge_kernels;
    r.analytic_prefix_embeddings = prefix_embeddings;
    r.analytic_prefix_residual = prefix_residual;
    r.analytic_prefix_relative_residual = prefix_relative_residual;
    r.spin_flip_reused_embeddings = flip_reused_embeddings;
    r.spin_flip_split_embeddings = flip_split_embeddings;
    r.largest_thermal_block = largest_block;
    r.sparse_weights = sparse_weights;
    r.stored_cluster_weights = weights.size();
    r.omitted_zero_weights = omitted_zero_weights;
    r.forbidden_weight_residual = forbidden_residual;
    r.forbidden_weight_relative_residual = forbidden_relative_residual;
    r.worker_threads = parallel ? limits.threads : 1;
    r.worker_batches = worker_batches;
    r.largest_worker_batch = largest_worker_batch;
    r.batched_kernels = batched_kernels;
    r.cluster_batch_limit = cluster_batch_limit;
    r.enumeration = enumeration;
    r.enumeration_seconds = enumeration_seconds;
    r.log_partition = total;
    r.energy = (-Real(1)) * total.derivative();
    r.heat_capacity = total.derivative().derivative().shifted(2);
    r.entropy = total + r.energy.shifted(1);
    r.expectation = source1.shifted(-1);
    r.susceptibility = Real(2) * source2.shifted(-1);
    r.clusters = embeddings;
    r.cluster_orbits = clusters.size();
    r.clusters_pruned = pruned;
    r.cache = cache.stats;
    symmetry_detail::reused(limits, batch && batch->local ? "local" : "thermal",
                            symmetry_stats.clusters_reused);
    r.symmetry = symmetry_stats;
    r.has_observable = p.has_observable;
    r.finite_traces = traces;
    if (batch) {
        r.largest_cluster_states = largest_states;
        r.max_components = max_components;
        r.peak_dense_workspace = peak;
        r.batch_dense_workspace_bound = parallel ? batch_peak : peak;
        finish_responses(r,*batch,responses,errors);
    }
    if (profile) {
        for (const auto &w : work) {
            auto &s = r.work_seconds;
            s["orbit_multiplicity"] += w.multiplicity;
            s["selection"] += w.selection;
            s["graph_isomorphism"] += w.graph;
            s["analytic_weights"] += w.analytic;
            s["operator_assembly"] += w.assembly;
            s["finite_trace"] += w.trace;
            s["subcluster_subtraction"] += w.subtraction;
            s["cleanup"] += w.cleanup;
        }
        auto &wall = r.phase_seconds;
        wall["enumeration"] = enumeration_seconds;
        wall["cluster_loop"] = loop_wall;
        wall["solve"] = solve_wall;
        if (parallel) {
            wall["prepare"] = prepare_wall;
            wall["publish"] = publish_wall;
        }
        wall["total"] = seconds_since(expansion_start);
    }
    return r;
}
} // namespace glc
