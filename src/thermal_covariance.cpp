#include "inventory_budget.hpp"
#include "exact_zero.hpp"
#include "glc/static_response.hpp"
#include "local_space.hpp"
#include "local_subsets.hpp"
#include "symmetry_internal.hpp"
#include "thermal_blocks.hpp"
#include "thermal_fisher.hpp"
#include "thermal_graph.hpp"
#include "thermal_leaf_bound.hpp"
#include "thermal_path.hpp"
#include "thermal_product.hpp"
#include "thermal_response.hpp"
#include "thermal_spin_flip.hpp"
#include "thermal_sum.hpp"
#include "workspace.hpp"
#include <array>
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
                    visit(n, std::abs(row[n]));
    }
    void clear_prefix(std::size_t terms, std::size_t minimum, const std::vector<Real> &raw) {
        std::size_t i = 0;
        endpoint_powers(terms, minimum, [&](std::size_t, Real residual) {
            const Real scale = raw.at(i++);
            if (!std::isfinite(scale) || !(residual <= 1e-9L * scale))
                throw std::runtime_error("thermal covariance linked-cluster cancellation failed");
        });
        for (auto *rows : {&means, &pairs})
            for (auto &row : *rows)
                std::fill_n(row.begin(), std::min(minimum, row.size()), Complex{});
    }
};

// Form Tr(A^dagger B P) directly by walking two sparse columns. There is no
// intermediate Hamiltonian or cyclic averaging. Keep cross traces complex.
// A is Hermitian, hence column k of A is also column k of A^dagger.
Complex adjacent(const Sparse &a, const Sparse &b, const Matrix &p, bool diagonal) {
    Complex result = 0;
    Real size = 0;
    for (int j = 0; j < b.outerSize(); ++j)
        for (Sparse::InnerIterator y(b, j); y; ++y)
            for (Sparse::InnerIterator x(a, y.row()); x; ++x) {
                const Complex term = x.value() * y.value() * p(j, x.row());
                result += term;
                if (diagonal)
                    size += std::abs(term);
            }
    return diagonal ? real_trace(result, size, "thermal variance") : result;
}

// Sum normalized traces across sectors *before* the power-series division.
// In particular the denominator and both means refer to the entire cluster.
void moments(Weight &w, const Sparse &h, const Operators &ops, std::size_t left, std::size_t right,
             bool same, std::size_t order, const Limits &limits,
             const std::vector<ThermalParity> &parity, std::size_t power, bool qfi) {
    Series z(order);
    std::vector<Series> means(ops.size(), Series(order));
    const bool compensate = limits.thermal_compensated_sums && limits.sector_blocks;
    TraceCorrection<> ez(order, compensate);
    std::vector<TraceCorrection<>> em(means.size(), ez);
    std::vector<TraceCorrection<Complex>> ep(w.pairs.size(), {order, compensate});
    trace_blocks(h, ops, limits.sector_blocks, [&](const Sparse &block, const Operators &local) {
        w.bytes = std::max(w.bytes, local_detail::square_workspace(
                                        block.rows(), (qfi ? 3 : 2) * sizeof(Complex),
                                        limits.dense_bytes_per_worker(), "thermal covariance"));
        Matrix p = Matrix::Identity(block.rows(), block.rows()), next;
        Real scale = Real(1) / h.rows();
        for (std::size_t n = 0; n <= order; ++n) {
            ez.add(z.c, n,
                   scale * real_trace(p.trace(), p.diagonal().cwiseAbs().sum(),
                                      "thermal covariance trace"));
            if (!power && !qfi)
                for (const auto &[i, a] : local) {
                    if (!parity[i].is_odd()) {
                        Complex value = 0;
                        Real size = 0;
                        for (int k = 0; k < a.outerSize(); ++k)
                            for (Sparse::InnerIterator x(a, k); x; ++x) {
                                const Complex term = x.value() * p(k, x.row());
                                value += term;
                                size += std::abs(term);
                            }
                        em[i].add(
                            means[i].c, n,
                            scale * real_contraction(value, a, p, "thermal component mean", size));
                    }
                    if (i >= left)
                        continue;
                    for (const auto &[j, b] : local) {
                        if (j < (same ? i : left) ||
                            parity[i].reversal.odd_product(parity[j].reversal))
                            continue;
                        const auto index = i * right + j - (same ? 0 : left);
                        ep[index].add(w.pairs[index], n, scale * adjacent(a, b, p, same && i == j));
                    }
                }
            if (n == order || !block.nonZeros())
                break;
            advance_power(block, p, next);
            p.swap(next);
            scale /= n + 1;
        }
        if (qfi && block.nonZeros()) {
            // P=-H. Keep the central split P^r B P^r, then advance only
            // the right leg. Swapping the legs conjugates the trace, so
            // one triangle suffices for Hermitian real-space generators.
            Matrix middle;
            for (const auto &[j, b] : local) {
                if (!same && j < left)
                    continue;
                middle = b;
                for (std::size_t r = 0; 2 * r <= order; ++r) {
                    p = middle;
                    Real norm = Real(1) / h.rows() / fisher::scale;
                    for (std::size_t k = 2; k <= 2 * r; ++k)
                        norm /= k;
                    for (std::size_t n = 2 * r; n <= order; ++n) {
                        if (auto weight = fisher::weights[n][r]) {
                            Real factor = norm * Real(weight) * (n == 2 * r ? 1 : 2);
                            for (const auto &[i, a] : local) {
                                if (i >= left || (same && i > j))
                                    continue;
                                Real value = 0;
                                for (int col = 0; col < a.outerSize(); ++col)
                                    for (Sparse::InnerIterator x(a, col); x; ++x)
                                        value += (std::conj(x.value()) * p(x.row(), col)).real();
                                const auto index = i * right + j - (same ? 0 : left);
                                ep[index].add(w.pairs[index], n, factor * value);
                            }
                        }
                        if (n == order)
                            break;
                        next.noalias() = p * block;
                        if (n == 2 * r && n + 2 <= order)
                            middle.noalias() = block * next;
                        p.swap(next);
                        norm /= n + 1;
                    }
                }
            }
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
                    Real size = 0;
                    const bool diagonal = same && i == j;
                    for (int col = 0; col < a.outerSize(); ++col)
                        for (Sparse::InnerIterator x(a, col); x; ++x) {
                            const Complex term = std::conj(x.value()) * p(x.row(), col);
                            value += term;
                            if (diagonal)
                                size += std::abs(term);
                        }
                    // In an energy basis each diagonal term is an absolute
                    // square times a real energy difference to this power.
                    if (diagonal)
                        value = real_contraction(value, a, p, "thermal diagonal moment", size);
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

enum class Measurement { moment, kubo, fisher };
struct ThermalInsertions {
    bool kubo, qfi;
    Prepared p;
    Limits limits;
    std::size_t order, power, total;
    int first;
    std::map<std::vector<Site>, int> supports;
    std::vector<Root> roots;
    StaticResult out;

    template <class T>
    ThermalInsertions(Prepared graph, std::size_t n, std::size_t k, const StaticRequest<T> &request,
                      Measurement kind)
        : kubo(kind == Measurement::kubo), qfi(kind == Measurement::fisher), p(std::move(graph)),
          limits(request.limits), order(n), power(k), total(n + k), first(int(p.terms.size())) {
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
                        // On a leading simple path all splits have the same
                        // trace. Their Fisher weights sum to zero.
                        w.pairs[i * right + j][n] = qfi ? 0 : s->c[n + 2];
                }
            if (path)
                return w; // already a reduced weight
            // A later component can disqualify a mixed path.
            w = Weight(left, right, false, order);
        }
        Basis basis(*p.model, cluster_sites(p, c), limits);
        finite(w, basis, c, count, rules, left, right, count == 1);
        return w;
    }

    void finite(Weight &w, const Basis &basis, const Cluster &c, std::size_t count,
                const ThermalReversal &rules, std::size_t left, std::size_t right, bool same) const {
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
            integrated(w, h, ops, left, right, same, order, limits, parity);
        else
            moments(w, h, ops, left, right, same, order, limits, parity, power, qfi);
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

    // Keep both endpoints of a directed marker. A child may have a different
    // canonical labelling from the parent. Its rows must be remapped before
    // subtraction, and translated to physical displacements only afterwards.
    StaticResult graph_run(const ThermalReversal &rules, Progress progress) {
        struct Mark {
            int a, b, component;
            bool operator==(const Mark &) const = default;
        };
        struct Table {
            std::vector<Mark> marks;
            Weight w;
        };
        struct Job {
            std::size_t id;
            Cluster terms;
            std::exception_ptr error;
        };
        bool bonds = std::any_of(supports.begin(), supports.end(),
                                 [](auto &s) { return s.first.size() == 2; });
        const bool products = limits.thermal_products;
        if (products) {
            if (qfi || total > Products::max_order)
                throw std::invalid_argument(
                    "thermal products require spatial or moment order plus power <= 12");
            out.method = "local_product_graph";
        }
        // Each H or commutator can add one vertex, as can each bond marker.
        // With onsite probes a spanning tree at total+1 has both
        // probes on leaves of trace degree two, or an unmarked leaf.
        // A positive commutator cancels in either case.
        int bound = int(total) + 1 + 2 * bonds - (products && power && !bonds);
        topology::Catalogue cat(ThermalGraphModel(p).lattice(first), bound, limits, progress);
        const auto bytes = sizeof(Row) + (order + 1) * sizeof(Complex);
        detail::check_support(cat.nodes.size(), sizeof(Table), cat.available());
        cat.charge(cat.nodes.size() * sizeof(Table));
        std::vector<Table> tables(cat.nodes.size());
        std::size_t reserved = 0;
        auto make = [&](std::size_t id) {
            const auto &sites = cat.nodes[id].sites;
            auto c = topology::internal(p, sites);
            auto &marks = tables[id].marks;
            for (auto &instance : c) {
                if (instance.term < first)
                    continue;
                auto vertex = [&](Site a) {
                    a.cell = a.cell + instance.origin;
                    return int(std::find(sites.begin(), sites.end(), a) - sites.begin());
                };
                auto &ends = p.terms[instance.term].sites;
                for (int comp : roots[instance.term - first].components)
                    marks.push_back({vertex(ends.front()), vertex(ends.back()), comp});
            }
            auto k = marks.size();
            if (k)
                detail::check_support(k + 1, bytes, cat.available());
            detail::check_support(k, (k + 1) * bytes + sizeof(Mark), cat.available());
            const auto space = k * ((k + 1) * bytes + sizeof(Mark));
            if (products) {
                // Linked product rows live only to the end of this job batch.
                detail::check_support(1, space, cat.available() - reserved);
                reserved += space;
            } else
                cat.charge(space);
            return Job{id, std::move(c), {}};
        };
        auto solve = [&](Job &job) {
            auto &node = cat.nodes[job.id];
            auto &[marks, w] = tables[job.id];
            const auto k = marks.size();
            if (!k)
                return;
#ifndef GLC_QUAD
            if (products) {
                std::vector<ProductMark> probes;
                for (auto &instance : job.terms) {
                    if (instance.term < first)
                        continue;
                    for (auto &q : roots[instance.term - first].matrices) {
                        auto &m = marks.at(probes.size());
                        probes.push_back({m.a, m.b, &q});
                    }
                }
                if (probes.size() != k)
                    throw std::logic_error("missing thermal product marker");
                w.bytes = product_pairs(p, job.terms, node.sites, probes, int(order),
                                        int(power), kubo, limits, w.means, w.pairs);
                return; // the trace cumulant is already the linked weight
            }
#endif
            Basis basis(*p.model, node.sites, limits);
            w = Weight(k, k, true, order);
            finite(w, basis, job.terms, markers(job.terms), rules, k, k, true);
            Real scale = 0;
            for (auto rows : {&w.means, &w.pairs})
                for (auto &row : *rows)
                    scale = std::max(scale, topology::largest(row));
            cat.children(node, [&](const topology::Child &child) {
                const auto &sub = tables[child.index];
                std::vector<std::size_t> into;
                for (auto m : sub.marks) {
                    m.a = child.into[m.a];
                    m.b = child.into[m.b];
                    auto it = std::find(marks.begin(), marks.end(), m);
                    if (it == marks.end())
                        throw std::logic_error("missing thermal subgraph marker");
                    into.push_back(it - marks.begin());
                }
                auto subtract = [](Row &a, const Row &b) {
                    for (std::size_t n = 0; n < a.size(); ++n)
                        a[n] -= b[n];
                };
                for (std::size_t i = 0; i < into.size(); ++i) {
                    subtract(w.means[into[i]], sub.w.means[i]);
                    for (std::size_t j = 0; j < into.size(); ++j)
                        subtract(w.pairs[into[i] * k + into[j]], sub.w.pairs[i * into.size() + j]);
                }
            });
            auto clean = [&](Row &row, std::size_t free_edges) {
                auto low = node.sites.size() - 1;
                topology::forbid_powers(row, low > free_edges ? low - free_edges : 0, scale);
            };
            for (std::size_t i = 0; i < k; ++i) {
                auto extra = power + (marks[i].a != marks[i].b);
                clean(w.means[i], extra);
                for (std::size_t j = 0; j < k; ++j)
                    clean(w.pairs[i * k + j], extra + (marks[j].a != marks[j].b));
            }
        };
        auto emit = [&](Job &, std::size_t id) {
            const auto &[marks, w] = tables[id];
            out.max_states = std::max(out.max_states, w.states);
            out.max_workspace = std::max(out.max_workspace, w.bytes);
            out.clusters += products ? !marks.empty() : w.states != 0;
            cat.visit(cat.nodes[id], [&](const topology::Sites &image) {
                ++out.abstract_embeddings;
                for (std::size_t i = 0; i < marks.size(); ++i) {
                    auto a = marks[i];
                    for (std::size_t n = 0; n <= order; ++n)
                        out.means[a.component][n] += w.means[i][n];
                    for (std::size_t j = 0; j < marks.size(); ++j) {
                        auto b = marks[j];
                        HoppingKey key{a.component, b.component, image[b.a].cell - image[a.a].cell};
                        auto &row = w.pairs[i * marks.size() + j];
                        if (std::all_of(row.begin(), row.end(),
                                        [](auto z) { return z == Complex{}; }))
                            continue;
                        auto [it, inserted] = out.covariance.try_emplace(key, order + 1);
                        if (inserted) {
                            // The output and the pending batch coexist until emit finishes.
                            detail::check_support(1, sizeof(HoppingKey) + bytes,
                                                  cat.available() - reserved);
                            cat.charge(sizeof(HoppingKey) + bytes);
                        }
                        for (std::size_t n = 0; n <= order; ++n)
                            it->second[n] += row[n];
                    }
                }
            });
            if (products) {
                reserved -= marks.size() * ((marks.size() + 1) * bytes + sizeof(Mark));
                tables[id] = {};
            }
        };
        topology::execute<Job>(cat, limits, make, solve, emit);
        out.workers = cat.workers;
        if (power || qfi)
            out.means.clear();
        return std::move(out);
    }

    Weight linked(const Cluster &c, std::size_t count, const ThermalReversal &rules,
                  const std::vector<ThermalPrefixTerm> &metadata, const std::vector<Real> &energy,
                  const std::map<Cluster, Weight> &previous) const {
        auto w = solve(c, count, rules);
        if (!w.states)
            return w;
        const auto beta = [&](std::size_t factors) {
            return factors > power ? factors - power : 0;
        };
        const auto terms = beta(c.size() - count);
        const auto minimum = beta(thermal_reduced_minimum(p, c, metadata, count));
        std::vector<Real> raw;
        if (minimum > terms && terms <= order) {
            Real unit = 0;
            for (std::size_t i = 0; i < c.size() - count; ++i)
                unit = std::max(unit, energy.at(c[i].term));
            std::array<Real, 33> scale;
            scale[0] = 1;
            for (std::size_t i = 1; i <= std::min(total, minimum + power); ++i)
                scale[i] = scale[i - 1] * unit;
            w.endpoint_powers(terms, minimum, [&](std::size_t n, Real value) {
                raw.push_back(scale[n + power] + value);
            });
        }
        for (auto &sub : local_detail::local_children(p, c)) {
            if (markers(sub) != count)
                continue;
            auto it = previous.find(canonicalize(p, std::move(sub)).terms);
            if (it != previous.end())
                w.subtract(it->second);
        }
        w.clear_prefix(terms, minimum, raw);
        return w;
    }

    // A graph key preserves the identities of ordered marks. A spatial
    // operation can instead permute marks and mix their channels. Verify the
    // centered probes on their actual supports, independently of the group
    // used for thermodynamics or for a sum of uniform sources.
    int channel(int root, int slot) const {
        return out.components.at(roots.at(root).components.at(slot)).channel;
    }

    int slot(const ChannelKey &key, int target) const {
        if (key.second == target)
            for (int j = 0; j < int(roots.at(target).components.size()); ++j)
                if (channel(target, j) == key.first)
                    return j;
        throw std::logic_error("incorrect thermal probe image");
    }

    // The span test alone can accept almost parallel probes whose coordinates
    // require large cancellations. Bound the amplification relative to each
    // target norm, independently of the units of either probe.
    bool conditioned(const PermutationSymmetry &op) const {
        for (int i = 0; i < int(roots.size()); ++i) {
            const int target = op.term_map.at(first + i) - first;
            std::vector<Real> sizes(roots.at(target).components.size());
            for (int j = 0; j < int(roots[i].components.size()); ++j)
                for (auto &x : op.action->channels.at({channel(i, j), i}))
                    sizes[slot(x.key, target)] += std::abs(x.factor) * roots[i].matrices[j].norm();
            for (std::size_t k = 0; k < sizes.size(); ++k)
                if (!(sizes[k] > 0 && std::isfinite(sizes[k]) &&
                      sizes[k] <= 8 * roots[target].matrices[k].norm()))
                    return false;
        }
        return true;
    }

    SymmetryInfo probe_group(const CompiledModel *local, const std::string &name) const {
        // Avoid a second group search for small jobs. The ordinary graph
        // cache already identifies most placements of a single fixed mark.
        if (!limits.use_symmetry || !limits.thermal_orbits || out.placements < 256)
            return {};
        // Local verification indexes the compiled interaction list. A zero
        // term omitted from the dense thermal inventory breaks that indexing.
        if (local && std::size_t(first) != local->terms.size())
            return {};
        auto policy = limits.symmetry ? std::make_shared<SymmetryRequest>(*limits.symmetry)
                                      : std::make_shared<SymmetryRequest>();
        if (roots.size() == 1 && policy->mode == SymmetryRequest::Mode::Fixed)
            return {};
        // An incomplete probe span may reduce the extra pass to translations.
        policy->require_reduction = false;
        auto limited = limits;
        limited.symmetry = policy;
        symmetry_detail::Input input(p);
        input.local = local;
        input.thermal = true;
        input.interactions = first;
        auto remaining = std::min(policy->max_bytes, limits.max_support_workspace_bytes);
        for (int i = 0; i < int(roots.size()); ++i) {
            const auto &r = roots[i];
            std::set<int> seen;
            for (int j = 0; j < int(r.components.size()); ++j) {
                const auto &q = out.components[r.components[j]];
                const auto bytes = sizeof(symmetry_detail::Source) +
                                   sizeof(Site) * p.terms[first + i].sites.size() +
                                   sizeof(Complex) * r.matrices[j].size();
                if (bytes > remaining || !seen.insert(q.channel).second)
                    return {};
                remaining -= bytes;
                input.sources.push_back({{q.channel, i},
                                         p.terms[first + i].sites,
                                         q.position,
                                         r.matrices[j],
                                         first + i});
            }
        }
        policy->max_bytes = remaining;
        SymmetryInfo group;
        try {
            group = symmetry_detail::verify(input, limited, name);
        } catch (const std::length_error &) {
            // Optional probe verification has its own working set. The
            // mandatory Hamiltonian verification retains the original limits.
            return {};
        }
        for (const auto &op : group.operations)
            if (!conditioned(op))
                return {};
        return group;
    }

    // Transport a fully subtracted weight. All interaction subsets transform
    // with the same marks, so subtraction commutes with this linear map.
    // The two conjugations are independent: antiunitarity acts on the source,
    // while a swap during canonical sorting reverses the ordered product.
    Weight transport(const Cluster &source, const Cluster &target, const Weight &w,
                     const PermutationSymmetry &op) const {
        const auto count = markers(source);
        const Placement from(source, first, count), to(target, first, count);
        const auto &action = *op.action;
        auto last = transform_cluster(op, Cluster(source.end() - count, source.end()));
        bool flip = count == 2 && last[1] < last[0];
        auto size = [&](int i) { return roots.at(i).components.size(); };
        Weight image(size(to.left), size(to.right), count == 1, order);
        image.states = w.states;
        image.bytes = w.bytes;
        auto add = [&](Row &dst, const Row &src, Complex factor) {
            for (std::size_t n = 0; n <= order; ++n)
                dst[n] += symmetry_detail::conjugate(
                    factor * symmetry_detail::conjugate(src[n], action.anti), flip);
        };
        for (int i = 0; i < int(size(from.left)); ++i)
            for (auto &x : action.channels.at({channel(from.left, i), from.left})) {
                int u = slot(x.key, flip ? to.right : to.left);
                if (count == 1)
                    add(image.means[u], w.means[i], x.factor);
                for (int j = 0; j < int(size(from.right)); ++j)
                    for (auto &y : action.channels.at({channel(from.right, j), from.right})) {
                        int v = slot(y.key, flip ? to.left : to.right);
                        auto dst = flip ? v * size(to.right) + u : u * size(to.right) + v;
                        add(image.pairs[dst], w.pairs[i * size(from.right) + j],
                            std::conj(x.factor) * y.factor);
                    }
            }
        return image;
    }

    StaticResult run(Progress progress, const CompiledModel *local = nullptr) {
        if (limits.symmetry && limits.symmetry->inspect_only)
            return std::move(out);
        const ThermalReversal rules(p, limits.thermal_exact_zeros);
        for (std::size_t i = 0; i < roots.size(); ++i)
            for (const auto &q : roots[i].matrices)
                roots[i].signs.push_back(rules.signs(p.terms[first + i], q));
        if (limits.abstract_graphs)
            return graph_run(rules, std::move(progress));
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
        // A beta^n coefficient has n + power Hamiltonian insertions. Even
        // the unsubtracted trace can vanish, so give its absolute error
        // allowance the same energy units, using only terms in this cluster.
        std::vector<Real> energy;
        if (!metadata.empty())
            for (int i = 0; i < first; ++i)
                energy.push_back(p.terms[i].h.cwiseAbs().maxCoeff());
        std::map<Cluster, Weight> previous;
        glc::detail::inventory_budget storage{limits.max_support_workspace_bytes};
        storage.clusters(clusters);
        const auto cap = limits.worker_batch_size ? limits.worker_batch_size : 8 * limits.threads;
        out.placements = clusters.size();
        const std::string pass = kubo    ? "spatial_kubo"
                                 : qfi   ? "spatial_fisher"
                                 : power ? "spatial_moment_" + std::to_string(power)
                                         : "spatial_covariance";
        auto group = graph ? probe_group(local, pass) : SymmetryInfo{};
        std::vector<symmetry_detail::BatchReuse> images;
        std::vector<const Weight *> saved;
        std::size_t start = 0, stop = 0;
        for (std::size_t begin = 0; begin < clusters.size();) {
            if (begin == stop) {
                start = begin;
                while (stop < clusters.size() && clusters[stop].size() == clusters[start].size())
                    ++stop;
                images.clear();
                saved.clear();
                // Bound the extra index and the shared grouping helper's
                // temporary location map. No weight is kept solely for reuse.
                const auto scratch = 256 + sizeof(Instance) * clusters[start].size();
                const auto budget = limits.max_support_workspace_bytes - group.bytes;
                if (group.operations.size() > 1 && stop - start <= budget / scratch) {
                    images = symmetry_detail::group(p, group, clusters, start, stop - start);
                    saved.resize(images.size());
                }
            }
            const auto end = std::min(stop, begin + cap);
            struct Job {
                KernelKey key;
                Weight value;
                const Weight *hit = nullptr;
                int duplicate = -1;
                const PermutationSymmetry *op = nullptr;
                std::exception_ptr error;
                const Weight &result() const {
                    return hit ? *hit : value;
                }
            };
            std::vector<Job> jobs(end - begin);
            const int workers = std::min<int>(limits.threads, jobs.size());
            out.workers = std::max(out.workers, workers);
            if (graph) {
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(workers) if (workers > 1)
#endif
                for (int k = 0; k < int(jobs.size()); ++k) {
                    auto &job = jobs[k];
                    const auto &c = clusters[begin + k];
                    try {
                        job.key = (*graph)(c, cluster_sites(p, c), markers(c));
                        job.hit = cache.peek(job.key);
                    } catch (...) {
                        job.error = std::current_exception();
                    }
                }
                // Exact graph hits take precedence. Choose the earliest job
                // for each new key before workers touch any finite traces.
                std::unordered_map<std::reference_wrapper<const KernelKey>, int, KernelHash,
                                   std::equal_to<KernelKey>>
                    pending;
                for (std::size_t k = 0; k < jobs.size(); ++k) {
                    auto &job = jobs[k];
                    if (job.error)
                        std::rethrow_exception(job.error);
                    if (job.hit)
                        continue;
                    if (jobs.size() <= limits.max_support_workspace_bytes / 128) {
                        auto [it, fresh] = pending.try_emplace(std::cref(job.key), int(k));
                        if (!fresh) {
                            job.duplicate = it->second;
                            continue;
                        }
                    }
                    if (!images.empty()) {
                        auto &image = images[begin + k - start];
                        if (image.op && (start + image.parent >= begin || saved[image.parent]))
                            job.op = &group.operations.at(image.op);
                    }
                }
            }
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(workers) if (workers > 1)
#endif
            for (int k = 0; k < int(jobs.size()); ++k) {
                auto &job = jobs[k];
                if (job.hit || job.duplicate >= 0 || job.op)
                    continue;
                const auto &c = clusters[begin + k];
                try {
                    const auto count = markers(c);
                    job.value = linked(c, count, rules, metadata, energy, previous);
                } catch (...) {
                    job.error = std::current_exception();
                }
            }
            for (std::size_t k = 0; k < jobs.size(); ++k) {
                auto &job = jobs[k];
                if (job.error)
                    std::rethrow_exception(job.error);
                const auto &c = clusters[begin + k];
                // Dependencies always point backwards. Resolve the entire
                // batch before moving any values into the child table.
                const auto index = begin + k - start;
                const Weight *stored = job.hit;
                if (job.duplicate >= 0) {
                    job.hit = &jobs[job.duplicate].result();
                    if (!images.empty())
                        stored = saved[begin - start + job.duplicate];
                    ++out.batch_hits;
                }
                if (job.hit)
                    ++out.graph_hits;
                else {
                    if (job.op) {
                        const auto parent = images[index].parent;
                        const auto &w = start + parent >= begin
                                            ? jobs[start + parent - begin].result()
                                            : *saved[parent];
                        job.value = transport(clusters[start + parent], c, w, *job.op);
                        ++out.symmetry_hits;
                    } else
                        out.clusters += job.value.states != 0;
                    if (graph) {
                        const auto &w = job.value;
                        stored = cache.insert(
                            std::move(job.key), w,
                            sizeof(w) + (w.means.size() + w.pairs.size()) *
                                            (sizeof(Row) + (order + 1) * sizeof(Complex)));
                    }
                }
                if (!images.empty())
                    saved[index] = stored;
                const auto &w = job.result();
                out.max_states = std::max(out.max_states, w.states);
                out.max_workspace = std::max(out.max_workspace, w.bytes);
                accumulate(c, markers(c), w);
            }
            // Copy the later aliases before moving their earlier owner,
            // including entries that did not fit in the cross-batch cache.
            for (std::size_t k = jobs.size(); k-- > 0;) {
                auto &job = jobs[k];
                const auto &c = clusters[begin + k];
                if (c.size() - markers(c) < total && c.size() < clusters.back().size()) {
                    const auto &w = job.hit ? *job.hit : job.value;
                    storage.key(previous, c);
                    storage.payload(w.means);
                    storage.payload(w.pairs);
                    previous.emplace(c, job.hit ? *job.hit : std::move(job.value));
                }
            }
            begin = end;
        }
        if (!group.operations.empty() && limits.symmetry && limits.symmetry->reuse)
            limits.symmetry->reuse(pass, out.symmetry_hits);
        if (power || qfi)
            out.means.clear();
        return std::move(out);
    }
};
} // namespace

static StaticResult insertions(const Model &m, std::size_t n, std::size_t power, Measurement kind,
                               const StaticRequest<Observable> &request, Progress progress) {
    if (request.limits.thermal_products && !request.limits.abstract_graphs)
        throw std::invalid_argument("thermal products require quantum spin abstract_graphs");
    ThermalInsertions driver(prepare_high_temperature(m, {}), n, power, request, kind);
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

static StaticResult insertions(const CompiledModel &m, std::size_t n, std::size_t power,
                               Measurement kind, const StaticRequest<LocalProbe> &request,
                               Progress progress) {
    if (request.limits.thermal_products)
        throw std::invalid_argument("thermal products require quantum spin abstract_graphs");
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
    ThermalInsertions driver(std::move(p), n, power, request, kind);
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
    return driver.run(std::move(progress), &m);
}
StaticResult thermal_qfi(const Model &m, std::size_t n, const StaticRequest<Observable> &req,
                         Progress progress) {
    return insertions(m, n, 0, Measurement::fisher, req, std::move(progress));
}
StaticResult thermal_qfi(const CompiledModel &m, std::size_t n,
                         const StaticRequest<LocalProbe> &req, Progress progress) {
    return insertions(m, n, 0, Measurement::fisher, req, std::move(progress));
}
StaticResult thermal_frequency_moment(const Model &m, std::size_t n, std::size_t power,
                                      const StaticRequest<Observable> &req, Progress progress) {
    return insertions(m, n, power, Measurement::moment, req, std::move(progress));
}
StaticResult thermal_kubo(const Model &m, std::size_t n, const StaticRequest<Observable> &req,
                          Progress progress) {
    return insertions(m, n, 0, Measurement::kubo, req, std::move(progress));
}
StaticResult thermal_frequency_moment(const CompiledModel &m, std::size_t n, std::size_t power,
                                      const StaticRequest<LocalProbe> &req, Progress progress) {
    return insertions(m, n, power, Measurement::moment, req, std::move(progress));
}
StaticResult thermal_kubo(const CompiledModel &m, std::size_t n,
                          const StaticRequest<LocalProbe> &req, Progress progress) {
    return insertions(m, n, 0, Measurement::kubo, req, std::move(progress));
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
