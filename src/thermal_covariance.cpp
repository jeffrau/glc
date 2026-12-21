#include "exact_zero.hpp"
#include "glc/static_response.hpp"
#include "local_space.hpp"
#include "local_subsets.hpp"
#include "thermal_blocks.hpp"
#include "thermal_graph.hpp"
#include "thermal_leaf_bound.hpp"
#include "thermal_path.hpp"
#include "thermal_product.hpp"
#include "thermal_response.hpp"
#include "thermal_spin_flip.hpp"
#include "thermal_sum.hpp"
#include "workspace.hpp"
#include <utility>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif

namespace glc {
namespace {
using namespace thermal_detail;
using Row = std::vector<Complex>;
using Rows = std::vector<Row>;

// A marker identifies the support of a translated observable. Group
// insertions on the same support, preserving their individual Fourier centers.
// One marker carries all means and ordered products on it. Two markers carry
// only the cross products. Subsets must retain exactly the same marker set.
struct Root {
    std::vector<int> components;
    std::vector<Matrix> matrices;
    std::vector<ThermalParity> signs;
};

struct Weight {
    Rows means, pairs;
    std::size_t states = 0, bytes = 0;
    Weight() = default;
    Weight(std::size_t left, std::size_t right, bool same, std::size_t n)
        : means(same ? left : 0, Row(n + 1)), pairs(left * right, Row(n + 1)) {}
    void subtract(const Weight &child) {
        auto minus = [](Rows &a, const Rows &b) {
            for (std::size_t i = 0; i < a.size(); ++i)
                for (std::size_t k = 0; k < a[i].size(); ++k)
                    a[i][k] -= b.at(i)[k];
        };
        minus(means, child.means);
        minus(pairs, child.pairs);
    }
    // Only the extra powers certified by the endpoint test need a
    // reference scale. The ordinary support-size cleanup is unconditional.
    template <class F> void endpoint_powers(std::size_t terms, std::size_t minimum, F visit) const {
        if (minimum <= terms)
            return;
        for (const auto *rows : {&means, &pairs})
            for (const auto &row : *rows)
                for (auto n = terms; n < minimum && n < row.size(); ++n)
                    visit(std::abs(row[n]));
    }
    void clear_prefix(std::size_t terms, std::size_t minimum, const std::vector<Real> &raw) {
        std::size_t i = 0;
        endpoint_powers(terms, minimum, [&](Real residual) {
            if (!(residual <= 1e-9L * (1 + raw.at(i++))))
                throw std::runtime_error("thermal covariance linked-cluster cancellation failed");
        });
        for (auto *rows : {&means, &pairs})
            for (auto &row : *rows)
                std::fill_n(row.begin(), std::min(minimum, row.size()), Complex{});
    }
};

// Form Tr(A^dagger B P) directly by walking two sparse columns. There is no
// intermediate Hamiltonian, cyclic averaging, or projection onto real values.
// A is Hermitian, hence column k of A is also column k of A^dagger.
Complex adjacent(const Sparse &a, const Sparse &b, const Matrix &p) {
    Complex result = 0;
    for (int j = 0; j < b.outerSize(); ++j)
        for (Sparse::InnerIterator y(b, j); y; ++y)
            for (Sparse::InnerIterator x(a, y.row()); x; ++x)
                result += x.value() * y.value() * p(j, x.row());
    return result;
}

// Sum normalized traces across sectors *before* the power-series division.
// In particular the denominator and both means refer to the entire cluster.
void moments(Weight &w, const Sparse &h, const Operators &ops, std::size_t left, std::size_t right,
             bool same, std::size_t order, const Limits &limits,
             const std::vector<ThermalParity> &parity, std::size_t power) {
    Series z(order);
    std::vector<Series> means(ops.size(), Series(order));
    const bool compensate = limits.thermal_compensated_sums && limits.sector_blocks;
    TraceCorrection<> ez(order, compensate);
    std::vector<TraceCorrection<>> em(means.size(), ez);
    std::vector<TraceCorrection<Complex>> ep(w.pairs.size(), {order, compensate});
    trace_blocks(h, ops, limits.sector_blocks, [&](const Sparse &block, const Operators &local) {
        w.bytes = std::max(w.bytes, local_detail::square_workspace(
                                        block.rows(), 2 * sizeof(Complex),
                                        limits.dense_bytes_per_worker(), "thermal covariance"));
        Matrix p = Matrix::Identity(block.rows(), block.rows()), next;
        Real scale = Real(1) / h.rows();
        for (std::size_t n = 0; n <= order; ++n) {
            ez.add(z.c, n, scale * checked_real(p.trace(), "thermal covariance trace"));
            if (!power)
                for (const auto &[i, a] : local) {
                    if (!parity[i].is_odd()) {
                        Complex value = 0;
                        for (int k = 0; k < a.outerSize(); ++k)
                            for (Sparse::InnerIterator x(a, k); x; ++x)
                                value += x.value() * p(k, x.row());
                        em[i].add(means[i].c, n,
                                  scale * checked_real(value, "thermal component mean"));
                    }
                    if (i >= left)
                        continue;
                    for (const auto &[j, b] : local) {
                        if (j < (same ? i : left) ||
                            parity[i].reversal.odd_product(parity[j].reversal))
                            continue;
                        const auto index = i * right + j - (same ? 0 : left);
                        ep[index].add(w.pairs[index], n, scale * adjacent(a, b, p));
                    }
                }
            if (n == order || !block.nonZeros())
                break;
            advance_power(block, p, next);
            p.swap(next);
            scale /= n + 1;
        }
        if (!power || !block.nonZeros())
            return;
        // Reuse the two dense buffers. block = -H. First build ad_H^k B,
        // then multiply it on the RIGHT by -H at every thermal order.
        // This keeps the ordered product even for complex mixed probes.
        // Tr(rho ad_H^k B) vanishes by cyclicity for every k > 0.
        for (const auto &[j, b] : local) {
            if (!same && j < left)
                continue;
            p = b;
            for (std::size_t k = 0; k < power; ++k) {
                next.noalias() = p * block;
                next.noalias() -= block * p;
                p.swap(next);
            }
            scale = Real(1) / h.rows();
            for (std::size_t n = 0; n <= order; ++n) {
                for (const auto &[i, a] : local) {
                    if (i >= left || (same && i > j))
                        continue;
                    Complex value = 0;
                    for (int col = 0; col < a.outerSize(); ++col)
                        for (Sparse::InnerIterator x(a, col); x; ++x)
                            value += std::conj(x.value()) * p(x.row(), col);
                    const auto index = i * right + j - (same ? 0 : left);
                    ep[index].add(w.pairs[index], n, scale * value);
                }
                if (n == order)
                    break;
                next.noalias() = p * block;
                p.swap(next);
                scale /= n + 1;
            }
        }
    });
    ez.finish(z.c);
    for (std::size_t i = 0; i < means.size(); ++i)
        em[i].finish(means[i].c);
    for (std::size_t i = 0; i < w.pairs.size(); ++i)
        ep[i].finish(w.pairs[i]);
    auto inverse = reciprocal(z);
    for (auto &m : means)
        m = m * inverse;
    for (std::size_t i = 0; i < left; ++i) {
        if (same)
            std::copy(means[i].c.begin(), means[i].c.end(), w.means[i].begin());
        for (std::size_t j = same ? i : 0; j < right; ++j) {
            auto &row = w.pairs[i * right + j];
            const auto disconnected = means[i] * means[same ? j : j + left];
            for (std::size_t n = order + 1; n-- > 0;) {
                Complex value = -disconnected.c[n];
                for (std::size_t k = 0; k <= n; ++k)
                    value += inverse.c[k] * row[n - k];
                row[n] = same && i == j ? checked_real(value, "thermal variance") : value;
                if (same && j != i)
                    w.pairs[j * right + i][n] = std::conj(value);
            }
        }
    }
}

// Keep each placement distinct until after subtraction. Use the same
// connected field derivatives as the uniform response, including its
// sector reduction, half powers, exact zero rules and workspace bounds.
void integrated(Weight &w, const Sparse &h, const Operators &ops, std::size_t left,
                std::size_t right, bool same, std::size_t order, const Limits &limits,
                const std::vector<ThermalParity> &parity) {
    Batch batch;
    batch.names.resize(ops.size());
    ThermalPairs pairs(std::in_place);
    for (std::size_t i = 0; i < left; ++i)
        for (std::size_t j = same ? i : 0; j < right; ++j)
            pairs->emplace_back(i, same ? j : j + left);
    batch.select(pairs);
    std::vector<bool> skip(batch.count());
    for (std::size_t i = 0; i < ops.size(); ++i)
        skip[i] = parity[i].is_odd();
    batch.each_pair(
        [&](auto i, auto j, auto index) { skip[index] = parity[i].odd_product(parity[j]); });
    auto trace = trace_insertions(h, ops, batch, skip, order + 2, limits);
    w.bytes = trace.workspace;
    // A log-Z source derivative includes beta once per insertion.
    if (same)
        for (std::size_t i = 0; i < left; ++i)
            for (std::size_t n = 0; n <= order; ++n)
                w.means[i][n] = trace.derivatives[i].c[n + 1];
    batch.each_pair([&](auto i, auto j, auto index) {
        if (!same)
            j -= left;
        for (std::size_t n = 0; n <= order; ++n)
            w.pairs[i * right + j][n] = trace.derivatives[index].c[n + 2];
        if (same && i != j)
            w.pairs[j * right + i] = w.pairs[i * right + j];
    });
}

struct ThermalInsertions {
    bool kubo;
    Prepared p;
    Limits limits;
    std::size_t order, power, total;
    int first;
    std::map<std::vector<Site>, int> supports;
    std::vector<Root> roots;
    StaticResult out;

    template <class T>
    ThermalInsertions(Prepared graph, std::size_t n, std::size_t k, const StaticRequest<T> &request,
                      bool integrated)
        : kubo(integrated), p(std::move(graph)), limits(request.limits), order(n), power(k),
          total(n + k), first(int(p.terms.size())) {
        if (power > 32 || order > 32 - power)
            throw std::invalid_argument("thermal order plus frequency power exceeds 32");
        if (request.A || request.B || request.correlations.empty())
            throw std::invalid_argument("thermal insertion requires correlation probes only");
        if (order > 32 || limits.threads < 1 || limits.threads > 256 ||
            limits.worker_batch_size > 65536)
            throw std::invalid_argument("invalid thermal covariance order or worker settings");
        limits.max_dense_workspace_bytes =
            std::min(limits.max_dense_workspace_bytes, request.workspace_bytes);
        out.derivative = Series(order);
        out.periodic_dimensions = p.model->dimension;
        for (const auto &q : request.correlations) {
            if (q.name.empty() ||
                std::find(out.channels.begin(), out.channels.end(), q.name) != out.channels.end())
                throw std::invalid_argument("thermal covariance requires unique nonempty names");
            out.channels.push_back(q.name);
        }
    }

    void insert(int channel, const std::vector<Site> &sites, Matrix op, std::string id,
                const Vec3 &center) {
        // Remove scalar offsets before multiplying probes. They cancel identically
        // in a covariance but can destroy small signals by roundoff. The full
        // component mean still needs this constant for unconnected pairs.
        const int index = int(out.components.size());
        out.components.push_back({channel, std::move(id), center});
        auto &mean = out.means.emplace_back(order + 1);
        mean[0] = checked_real(op.trace(), "thermal probe trace") / op.rows();
        op.diagonal().array() -= mean[0];
        if (exact_zero(op))
            return;
        auto [it, fresh] = supports.try_emplace(sites, int(roots.size()));
        if (fresh) {
            roots.emplace_back();
            p.terms.push_back({-1, sites, Matrix::Zero(op.rows(), op.cols()), op});
        } else {
            // Only certify zero partial traces when true for every component.
            auto &witness = p.terms[first + it->second].q;
            if (sites.size() == 2 || !thermal_traceless(op))
                witness.setIdentity();
        }
        auto &root = roots[it->second];
        root.components.push_back(index);
        root.matrices.push_back(std::move(op));
    }

    std::size_t markers(const Cluster &c) const {
        return marker_count(c, first);
    }

    Weight solve(const Cluster &c, std::size_t count, const ThermalReversal &rules) const {
        const auto &a = roots[c[c.size() - count].term - first];
        const auto &b = roots[c.back().term - first];
        const auto left = a.components.size(), right = b.components.size();
        Weight w(left, right, count == 1, order);
        // On the leading exchange path each site has only two spin factors,
        // so their trace is independent of ordering. Never use the next-order
        // Kubo correction for adjacent insertions.
        if (!power && limits.thermal_path_weights && count == 2 &&
            (c.size() == order + 2 || (kubo && c.size() == order + 1)) && !p.spins.empty() &&
            p.terms[c[c.size() - 2].term].sites.size() == 1 &&
            p.terms[c.back().term].sites.size() == 1) {
            bool path = true;
            for (std::size_t i = 0; i < left && path; ++i)
                for (std::size_t j = 0; j < right; ++j) {
                    auto s = thermal_path_series(p, c, order + 2, kubo,
                                                 {&a.matrices[i], &b.matrices[j]});
                    if (!s) {
                        path = false;
                        break;
                    }
                    for (std::size_t n = c.size() - 2; n <= order; ++n)
                        w.pairs[i * right + j][n] = s->c[n + 2];
                }
            if (path)
                return w; // already a reduced weight
            // A later component can disqualify a mixed path.
            w = Weight(left, right, false, order);
        }
        Basis basis(*p.model, cluster_sites(p, c), limits);
        w.states = basis.size;
        detail::check_support(basis.size, 8 * sizeof(int), basis.support_bytes);
        Cluster terms(c.begin(), c.end() - count);
        Sparse h = -sparse_cluster_operator(p, terms, basis);
        Operators ops;
        std::vector<ThermalParity> parity;
        const auto allowed = rules.selected(terms);
        for (auto t = c.size() - count; t < c.size(); ++t) {
            auto sites = p.terms[c[t].term].sites;
            for (auto &s : sites)
                s.cell = s.cell + c[t].origin;
            const auto &root = roots[c[t].term - first];
            for (std::size_t j = 0; j < root.matrices.size(); ++j) {
                const auto &matrix = root.matrices[j];
                parity.push_back(allowed);
                parity.back() &= root.signs[j];
                std::vector<Eigen::Triplet<Complex>> entries;
                add_embedded(entries, basis, sites, matrix);
                auto &op = ops.emplace_back(ops.size(), Sparse(basis.size, basis.size)).second;
                op.setFromTriplets(entries.begin(), entries.end());
            }
        }
        if (kubo)
            integrated(w, h, ops, left, right, count == 1, order, limits, parity);
        else
            moments(w, h, ops, left, right, count == 1, order, limits, parity, power);
        return w;
    }

    void accumulate(const Cluster &c, std::size_t count, const Weight &w) {
        const Placement placement(c, first, count);
        const auto &a = roots[placement.left].components, &b = roots[placement.right].components;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (placement.coincident)
                for (std::size_t n = 0; n <= order; ++n)
                    out.means[a[i]][n] += w.means[i][n];
            for (std::size_t j = 0; j < b.size(); ++j) {
                auto &row = w.pairs[i * b.size() + j];
                placement.pairs(a[i], b[j], [&](HoppingKey key, bool reverse) {
                    auto &sum = out.covariance.try_emplace(key, order + 1).first->second;
                    for (std::size_t n = 0; n <= order; ++n)
                        sum[n] += reverse ? std::conj(row[n]) : row[n];
                });
            }
        }
    }

    StaticResult run(Progress progress) {
        if (limits.symmetry && limits.symmetry->inspect_only)
            return std::move(out);
        const ThermalReversal rules(p, limits.thermal_exact_zeros);
        for (std::size_t i = 0; i < roots.size(); ++i)
            for (const auto &q : roots[i].matrices)
                roots[i].signs.push_back(rules.signs(p.terms[first + i], q));
        // Every term of beta^n contains n + power copies of H, in addition
        // to the two zero-cost roots. Endpoint trace bounds count all of them.
        std::vector<bool> flags(p.terms.size());
        std::fill(flags.begin() + first, flags.end(), true);
        auto allowed = [&](const Cluster &c) { return allowed_markers(c, first, total); };
        auto clusters =
            enumerate_clusters(p, total + 2, limits, progress, false, false, nullptr, allowed,
                               {.concurrent_filter = true,
                                .thermal_source_only = &flags,
                                .stats = &out.enumeration,
                                .thermal_markers = true});
        const bool bridges = !power && limits.selection_rules && !p.spins.empty() &&
                             std::all_of(supports.begin(), supports.end(),
                                         [](const auto &s) { return s.first.size() == 1; });
        std::erase_if(clusters, [&](const Cluster &c) {
            return c.back().term < first ||
                   (bridges && thermal_minimum_order(p, c) > order + markers(c));
        });
        // The ordered roots stay fixed in the graph key. Distances and phases
        // belong to the embedding and are applied only after a cache lookup.
        KernelCache<Weight> cache(limits.thermal_graphs ? limits.kernel_cache_bytes : 0);
        std::optional<ThermalGraphModel> graph;
        if (cache.enabled())
            graph.emplace(p);
        std::vector<ThermalPrefixTerm> metadata;
        if (limits.thermal_exact_zeros && limits.thermal_order_bound_zeros)
            metadata = thermal_metadata(p);
        std::map<Cluster, Weight> previous;
        const auto cap = limits.worker_batch_size ? limits.worker_batch_size : 8 * limits.threads;
        for (std::size_t begin = 0; begin < clusters.size();) {
            std::size_t end = begin + 1;
            while (end < clusters.size() && end - begin < cap &&
                   clusters[end].size() == clusters[begin].size())
                ++end;
            struct Job {
                KernelKey key;
                Weight value;
                const Weight *hit = nullptr;
                std::exception_ptr error;
            };
            std::vector<Job> jobs(end - begin);
            const int workers = std::min<int>(limits.threads, jobs.size());
            out.workers = std::max(out.workers, workers);
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(workers) if (workers > 1)
#endif
            for (int k = 0; k < int(jobs.size()); ++k) {
                auto &job = jobs[k];
                const auto &c = clusters[begin + k];
                try {
                    const auto count = markers(c);
                    if (graph) {
                        job.key = (*graph)(c, cluster_sites(p, c), count);
                        job.hit = cache.peek(job.key);
                        if (job.hit)
                            continue;
                    }
                    auto &w = job.value;
                    w = solve(c, count, rules);
                    if (!w.states)
                        continue;
                    const auto beta = [&](std::size_t factors) {
                        return factors > power ? factors - power : 0;
                    };
                    const auto terms = beta(c.size() - count);
                    const auto minimum = beta(thermal_reduced_minimum(p, c, metadata, count));
                    std::vector<Real> raw;
                    w.endpoint_powers(terms, minimum, [&](Real value) { raw.push_back(value); });
                    for (auto &sub : local_detail::local_children(p, c)) {
                        if (markers(sub) != count)
                            continue;
                        auto it =
                            std::as_const(previous).find(canonicalize(p, std::move(sub)).terms);
                        if (it != previous.end())
                            w.subtract(it->second);
                    }
                    w.clear_prefix(terms, minimum, raw);
                } catch (...) {
                    job.error = std::current_exception();
                }
            }
            for (std::size_t k = 0; k < jobs.size(); ++k) {
                auto &job = jobs[k];
                if (job.error)
                    std::rethrow_exception(job.error);
                const auto &c = clusters[begin + k];
                const auto &w = job.hit ? *job.hit : job.value;
                if (job.hit)
                    ++out.graph_hits;
                else {
                    out.clusters += w.states != 0;
                    if (graph)
                        cache.insert(std::move(job.key), w,
                                     sizeof(w) + (w.means.size() + w.pairs.size()) *
                                                     (sizeof(Row) + (order + 1) * sizeof(Complex)));
                }
                out.max_states = std::max(out.max_states, w.states);
                out.max_workspace = std::max(out.max_workspace, w.bytes);
                accumulate(c, markers(c), w);
                if (c.size() - markers(c) < total && c.size() < clusters.back().size())
                    previous.emplace(c, job.hit ? *job.hit : std::move(job.value));
            }
            begin = end;
        }
        if (power)
            out.means.clear();
        return std::move(out);
    }
};
} // namespace

static StaticResult insertions(const Model &m, std::size_t n, std::size_t power, bool kubo,
                               const StaticRequest<Observable> &request, Progress progress) {
    ThermalInsertions driver(prepare_high_temperature(m, {}), n, power, request, kubo);
    for (int k = 0; k < int(request.correlations.size()); ++k) {
        auto &q = request.correlations[k];
        if (!q.enabled)
            throw std::invalid_argument("disabled thermal covariance probe");
        q.validate(m);
        for (int a = 0; a < int(q.onsite.size()); ++a)
            if (!exact_zero(q.onsite[a]))
                driver.insert(k, {{{}, a}}, q.onsite[a], "spin_" + std::to_string(a),
                              m.atoms[a].position);
        for (int t = 0; t < int(q.bonds.size()); ++t) {
            if (exact_zero(q.bonds[t]))
                continue;
            const auto &b = m.bonds[t];
            Vec3 pos = thermal_detail::bond_center(m.atoms[b.a].position, m.atoms[b.b].position,
                                                   b.displacement);
            driver.insert(k, {{{}, b.a}, {b.displacement, b.b}}, q.bonds[t],
                          "bond_" + std::to_string(t), pos);
        }
    }
    return driver.run(std::move(progress));
}

static StaticResult insertions(const CompiledModel &m, std::size_t n, std::size_t power, bool kubo,
                               const StaticRequest<LocalProbe> &request, Progress progress) {
    if (!m.thermal)
        throw std::invalid_argument("thermal covariance requires compile_local with thermal=true");
    auto geometry = m.geometry();
    for (std::size_t i = 0; i < m.model.sites.size(); ++i)
        geometry.atoms[i].twice_spin = m.model.sites[i].dimension() - 1;
    Prepared p;
    p.model = &geometry;
    p.diagonal_links.resize(geometry.bonds.size(), false);
    for (auto &term : m.terms) {
        auto h = term.dense(request.workspace_bytes);
        if (!exact_zero(h))
            p.terms.push_back({-1, term.sites, h, Matrix::Zero(h.rows(), h.cols())});
    }
    ThermalInsertions driver(std::move(p), n, power, request, kubo);
    driver.limits.thermal_graphs = request.limits.high_field_graphs;
    for (int k = 0; k < int(request.correlations.size()); ++k) {
        auto &q = request.correlations[k];
        if (q.components.empty())
            throw std::invalid_argument("empty thermal covariance probe");
        for (auto &component : q.components) {
            auto op = local_detail::rotate_component(m, component, geometry.dimension);
            driver.insert(k, op.sites, op.dense(request.workspace_bytes), component.id,
                          component.position);
        }
    }
    return driver.run(std::move(progress));
}
StaticResult thermal_frequency_moment(const Model &m, std::size_t n, std::size_t power,
                                      const StaticRequest<Observable> &req, Progress progress) {
    return insertions(m, n, power, false, req, std::move(progress));
}
StaticResult thermal_kubo(const Model &m, std::size_t n, const StaticRequest<Observable> &req,
                          Progress progress) {
    return insertions(m, n, 0, true, req, std::move(progress));
}
StaticResult thermal_frequency_moment(const CompiledModel &m, std::size_t n, std::size_t power,
                                      const StaticRequest<LocalProbe> &req, Progress progress) {
    return insertions(m, n, power, false, req, std::move(progress));
}
StaticResult thermal_kubo(const CompiledModel &m, std::size_t n,
                          const StaticRequest<LocalProbe> &req, Progress progress) {
    return insertions(m, n, 0, true, req, std::move(progress));
}
StaticResult thermal_covariance(const Model &m, std::size_t n,
                                const StaticRequest<Observable> &request, Progress progress) {
    return thermal_frequency_moment(m, n, 0, request, std::move(progress));
}
StaticResult thermal_covariance(const CompiledModel &m, std::size_t n,
                                const StaticRequest<LocalProbe> &request, Progress progress) {
    return thermal_frequency_moment(m, n, 0, request, std::move(progress));
}
} // namespace glc
