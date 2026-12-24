#include "thermal_response.hpp"
#include "exact_zero.hpp"
#include "formal.hpp"
#include "local_space.hpp"
#include "symmetry_internal.hpp"
#include "thermal_blocks.hpp"
#include "thermal_leaf_bound.hpp"
#include "thermal_path.hpp"
#include "thermal_product.hpp"
#include "thermal_spin_flip.hpp"
#include "thermal_sum.hpp"
#include "thermal_timing.hpp"
#include "workspace.hpp"
#include <numeric>

namespace glc {
namespace thermal_detail {
namespace {
void add_name(Batch &b, const std::string &name) {
    if (name.empty() || std::find(b.names.begin(), b.names.end(), name) != b.names.end())
        throw std::invalid_argument("thermal observables require unique nonempty names");
    b.names.push_back(name);
}

// The scalar enumerator needs only necessary conditions. Keep a witness
// for any nonzero partial trace. Never infer a zero by summing channels.
void metadata(Prepared &p, const Batch &batch) {
    for (std::size_t i = 0; i < p.terms.size(); ++i) {
        auto &term = p.terms[i];
        const auto &ops = batch.sources[i];
        if (ops.empty())
            continue;
        term.q = ops.begin()->second;
        if (term.sites.size() == 1) {
            for (const auto &[index, op] : ops)
                if (!thermal_traceless(op)) {
                    term.q = op;
                    break;
                }
        } else {
            // Keep a bilinear witness only when EVERY source has exact
            // zero partial traces on both legs. A generic two-site source
            // can contain a one-site part, even if the first one does not.
            if (ops.size() > 1) {
                int da = p.model->atoms[term.sites[0].basis].twice_spin + 1;
                int db = p.model->atoms[term.sites[1].basis].twice_spin + 1;
                for (const auto &[index, op] : ops)
                    if (!thermal_traceless(op, 1, da) || !thermal_traceless(op, da, db)) {
                        term.q.setIdentity();
                        break;
                    }
            }
            if (term.model_bond >= 0)
                p.q_bonds[term.model_bond] = term.q;
        }
    }
}

// X_j = [s^j] (-H+sQ)^k. Left multiplication adds the next operator
// in every possible position as k increases. Tr(X_i Y_j) is a Frobenius
// contraction because each coefficient of a Hermitian power is Hermitian.
void field_moments(const Sparse &h, const Sparse &q, Series &z, std::vector<Series> &dz,
                   TraceCorrection<> &ez, std::vector<TraceCorrection<>> &edz,
                   const std::vector<Real> &scale, bool half, bool odd_source) {
    const auto order = z.order();
    const auto degree = dz.size();
    std::vector<Matrix> x(degree + 1), y(degree + 1);
    x[0] = Matrix::Identity(h.rows(), h.cols());
    auto add = [&](std::size_t n, std::size_t j, Real value) {
        auto &row = j ? dz[j - 1] : z;
        auto &correction = j ? edz[j - 1] : ez;
        correction.add(row.c, n, scale[n] * value);
    };
    for (std::size_t k = 1; k <= (half ? (order + 1) / 2 : order); ++k) {
        const auto top = std::min(degree, k);
        for (std::size_t j = 0; j <= top; ++j) {
            if (j < k) {
                y[j].noalias() = h * x[j];
                if (j)
                    y[j].noalias() += q * x[j - 1];
            } else {
                y[j].noalias() = q * x[j - 1];
            }
            if (!half && !(odd_source && j % 2))
                add(k, j, real_contraction(y[j].trace(), Matrix::Identity(h.rows(), h.cols()),
                                           y[j], "thermal field trace",
                                           y[j].diagonal().cwiseAbs().sum()));
        }
        if (half) {
            auto contract = [&](std::size_t n, const auto &right, std::size_t right_degree) {
                for (std::size_t i = 0; i <= top; ++i)
                    for (std::size_t j = 0; j <= std::min(degree - i, right_degree); ++j)
                        if (!(odd_source && (i + j) % 2))
                            add(n, i + j, std::real(y[i].cwiseProduct(right[j].conjugate()).sum()));
            };
            contract(2 * k - 1, x, k - 1);
            if (2 * k <= order)
                contract(2 * k, y, k);
        }
        x.swap(y);
    }
}

// P_k=(-H)^k, D_j,k=dP_k/ds_j for -H+sum(s_i Q_i). Cyclicity gives
// Tr(Q_i P_(n-1))/(n-1)! and Tr(Q_i D_j,n-1)/(n-1)! for the derivatives
// of the normalized partition function, before division by dimension.
// Only first derivative matrices are needed, irrespective of pair count.
struct Contractions {
    std::vector<std::vector<std::pair<std::size_t, std::size_t>>> pairs;
    std::vector<bool> tangent;
    std::size_t count = 0;
    Contractions(const Batch &batch, const Operators &ops, const std::vector<bool> &skip)
        : pairs(ops.size()), tangent(ops.size()) {
        if (batch.field_order > 2 || (batch.selected && batch.selected->empty()))
            return;
        std::vector<std::size_t> position(batch.names.size(), ops.size());
        for (std::size_t i = 0; i < ops.size(); ++i)
            position[ops[i].first] = i;
        batch.each_pair([&](auto a, auto b, auto index) {
            auto i = position[a], j = position[b];
            if (i < ops.size() && j < ops.size() && !skip[index]) {
                pairs[i].emplace_back(j, index);
                count += !tangent[j];
                tangent[j] = true;
            }
        });
    }
};

void moments(const Sparse &h, const Operators &ops,
             const Contractions &plan, Series &z, std::vector<Series> &dz, TraceCorrection<> &ez,
             std::vector<TraceCorrection<>> &edz, const std::vector<Real> &scale, bool half,
             const std::vector<bool> &skip) {
    const int d = h.rows();
    const std::size_t order = z.order();
    Matrix p = Matrix::Identity(d, d);
    std::vector<Matrix> deriv(ops.size()), b(ops.size());
    for (std::size_t j = 0; j < ops.size(); ++j)
        if (plan.tangent[j])
            deriv[j] = Matrix::Zero(d, d);
    auto product = [](const Matrix &left, const Matrix &hermitian) {
        return std::real(left.cwiseProduct(hermitian.conjugate()).sum());
    };
    auto trace_product = [](const Sparse &a, const Matrix &b) {
        Complex value = 0;
        for (int col = 0; col < a.outerSize(); ++col)
            for (Sparse::InnerIterator it(a, col); it; ++it)
                value += it.value() * b(col, it.row());
        return real_contraction(value, a, b, "mixed thermal trace");
    };
    for (std::size_t k = 0; k < (half ? (order + 1) / 2 : order); ++k) {
        const std::size_t n = (half ? 2 * k : k) + 1;
        Matrix next;
        if (!half)
            next.noalias() = h * p;
        else if (k == 0)
            next = h;
        else
            advance_power(h, p, next);
        // The full-power route has already formed the matrix products.
        // Keep the operands for the norm bound if their diagonal cancels.
        auto full_trace = [&](const Sparse &left, const Matrix &value, const char *context) {
            return real_contraction(value.trace(), left, p, context,
                                    value.diagonal().cwiseAbs().sum());
        };
        ez.add(z.c, n,
               scale[n] * (half ? product(p, next) : full_trace(h, next, "thermal trace")));
        for (std::size_t i = 0; i < ops.size(); ++i) {
            auto &[a, q] = ops[i];
            // In the half-power route the previous even contraction
            // already computed Q_i P_k. Only Q_i P_0 needs initialization.
            if (!half)
                b[i].noalias() = q * p;
            else if (k == 0)
                b[i] = q;
            if (!skip[a])
                edz[a].add(
                    dz[a].c, n,
                    n * scale[n] *
                        (half ? product(b[i], p) : full_trace(q, b[i], "thermal source")));
            for (auto [j, index] : plan.pairs[i]) {
                const Real trace = half ? 2 * product(b[i], deriv[j]) : trace_product(q, deriv[j]);
                edz[index].add(dz[index].c, n, n * scale[n] * trace);
            }
        }
        if (n == order)
            break;
        // Once all odd contractions are complete, advance every tangent
        // together. For even n split D_(2k+1) across P_k P_(k+1).
        std::vector<Matrix> advanced(ops.size());
        for (std::size_t i = 0; i < ops.size(); ++i) {
            if (!plan.tangent[i])
                continue;
            if (!half)
                advanced[i] = h * deriv[i] + b[i];
            else if (k == 0)
                advanced[i] = b[i];
            else {
                advance_power(h, deriv[i], advanced[i]);
                advanced[i] += b[i];
            }
        }
        if (half) {
            ez.add(z.c, n + 1, scale[n + 1] * next.squaredNorm());
            for (std::size_t i = 0; i < ops.size(); ++i) {
                auto &[a, q] = ops[i];
                Matrix right = q * next;
                if (!skip[a])
                    edz[a].add(dz[a].c, n + 1, (n + 1) * scale[n + 1] * product(b[i], next));
                for (auto [j, index] : plan.pairs[i]) {
                    edz[index].add(dz[index].c, n + 1,
                                   (n + 1) * scale[n + 1] *
                                       (product(b[i], advanced[j]) + product(right, deriv[j])));
                }
                b[i].swap(right);
            }
        }
        p.swap(next);
        deriv.swap(advanced);
    }
}

// Signs are calculated for the original operators, never the witness
// matrices used by the graph enumerator.
template<class Signs>
void mark_zeros(std::vector<bool> &skip, const Batch &batch, const std::vector<Signs> &q) {
    if (batch.field_order > 2) {
        if (q.front().is_odd())
            for (std::size_t k = 0; k < skip.size(); k += 2)
                skip[k] = true;
        return;
    }
    for (std::size_t i = 0; i < q.size(); ++i) {
        if (q[i].is_odd())
            skip[i] = true;
    }
    batch.each_pair([&](auto i, auto j, auto index) {
        if (q[i].odd_product(q[j]))
            skip[index] = true;
    });
}
} // namespace

TracePlan::TracePlan(const Prepared &p, const Batch *batch, const Limits &limits)
    : automatic(p, (limits.thermal_exact_zeros && (batch || p.has_observable)) ||
                       (!batch && limits.sector_blocks && limits.thermal_spin_flip),
                !batch && p.has_observable),
      split(!batch && limits.sector_blocks && limits.thermal_spin_flip),
      zeros(limits.thermal_exact_zeros && (batch || p.has_observable)),
      forbidden(batch ? batch->count() : 1) {
    if (!zeros)
        return;
    if (!batch) {
        forbidden[0] = automatic.all().is_odd();
        return;
    }
    std::vector<ThermalParity> q(batch->names.size(), automatic.all());
    sources.resize(p.terms.size());
    for (std::size_t t = 0; t < p.terms.size(); ++t)
        for (const auto &[id, op] : batch->sources[t]) {
            auto sign = automatic.signs(p.terms[t], op);
            sources[t].emplace_back(id, sign);
            q[id] &= sign;
        }
    mark_zeros(forbidden, *batch, q);
    // If every source has a definite sign under both maps on the whole
    // model, any further subset-only zeros concern absent operators.
    if (std::all_of(q.begin(), q.end(), [](ThermalParity x) {
            return (x.reversal.even || x.reversal.odd) && (x.time.even || x.time.odd);
        }))
        sources.clear();
}

void TracePlan::consider(const Prepared &p, const Batch *batch, const SymmetryAction &action) {
    // Spatial verification uses tolerances. Recheck every term exactly
    // before ruling out even a very small response. Only keep identities
    // that hold on every subset, independently of graph labelling.
    auto u = TraceAction::exact(action);
    if (!u)
        return;
    std::vector<TraceSigns> q(batch ? batch->names.size() : 1);
    for (std::size_t t = 0; t < p.terms.size(); ++t) {
        const auto &term = p.terms[t];
        if (!u->signs(term, term.h).even)
            return;
        if (batch) {
            for (const auto &[id, op] : batch->sources[t])
                q[id] &= u->signs(term, op);
        } else
            q[0] &= u->signs(term, term.q);
    }
    if (batch)
        mark_zeros(forbidden, *batch, q);
    else if (q[0].is_odd())
        forbidden[0] = true;
}

TracePlan::Scalar TracePlan::scalar(const Cluster &c) const {
    const auto all = automatic.all();
    bool odd = !forbidden.empty() && forbidden.front();
    bool even = split && all.reversal.even;
    // A globally odd probe may vanish on this support. In that case
    // the Hamiltonian alone can still admit the even block reduction.
    if ((split && !even) || (zeros && !odd && !(all.reversal.even && all.time.even))) {
        const auto sign = automatic.selected(c);
        odd |= zeros && sign.is_odd();
        even |= split && sign.reversal.even;
    }
    return {odd, even};
}

std::vector<bool> TracePlan::derivatives(const Batch &batch, const Cluster &c) const {
    auto skip = forbidden;
    if (!sources.empty()) {
        std::vector<ThermalParity> q(batch.names.size(), automatic.selected(c));
        for (auto i : c)
            for (auto [id, sign] : sources[i.term])
                q[id] &= sign;
        mark_zeros(skip, batch, q);
    }
    return skip;
}

// Both endpoint assignments contribute to a mixed derivative. A repeated
// channel occurs only once in this product, but differentiating s_i^2 gives 2.
std::optional<std::vector<Series>> path(const Prepared &p, const Batch &batch, const Cluster &c,
                                        std::size_t order, bool next) {
    if (c.size() < 3 || order - c.size() > (next ? 1u : 0u))
        return {};
    std::array<int, 2> endpoints;
    int found = 0;
    for (auto i : c) {
        const auto &t = p.terms[i.term];
        if (t.sites.size() == 1 && exact_zero(t.h)) {
            if (found == 2 || batch.sources[i.term].empty())
                return {};
            endpoints[found++] = i.term;
        } else if (!batch.sources[i.term].empty())
            return {};
    }
    if (found != 2)
        return {};
    std::vector<Series> result(batch.count(), Series(order));
    for (auto &[i, left] : batch.sources[endpoints[0]])
        for (auto &[j, right] : batch.sources[endpoints[1]]) {
            auto index = batch.pair(i, j);
            if (!index)
                continue;
            auto s = thermal_path_series(p, c, order, next, {&left, &right});
            if (!s)
                return {};
            auto &entry = result[*index];
            entry = entry + (i == j ? Real(2) : Real(1)) * *s;
        }
    return result;
}

Trace trace(const Prepared &p, const Batch &batch, const TracePlan &rules,
            const Cluster &c, const Basis &basis,
            std::size_t order, const Limits &limits, WorkTimer &timer) {
    using Entries = std::vector<Eigen::Triplet<Complex>>;
    const int d = basis.size;
    // Each operator has its own set of terms, including supports absent from H.
    std::map<std::size_t, Entries> entries;
    for (auto instance : c) {
        auto sites = p.terms[instance.term].sites;
        for (auto &s : sites)
            s.cell = s.cell + instance.origin;
        for (auto &[id, q] : batch.sources[instance.term])
            add_embedded(entries[id], basis, sites, q);
    }
    std::vector<std::pair<std::size_t, Sparse>> ops;
    for (auto &[id, e] : entries) {
        Sparse q(d, d);
        q.setFromTriplets(e.begin(), e.end());
        q.prune([](int, int, Complex z) { return z != Complex{}; });
        if (q.nonZeros())
            ops.emplace_back(id, std::move(q));
    }
    entries.clear();
    Sparse h = -sparse_cluster_operator(p, c, basis);
    timer.next(&Work::trace);
    return trace_insertions(h, ops, batch, rules.derivatives(batch, c), order, limits);
}

Trace trace_insertions(const Sparse &h, const Operators &ops, const Batch &batch,
                       const std::vector<bool> &skip, std::size_t order, const Limits &limits) {
    const auto d = h.rows();
    std::vector<Real> scale(order + 1, Real(1) / d);
    for (std::size_t k = 1; k <= order; ++k)
        scale[k] = scale[k - 1] / k;
    Series z(order, 1);
    std::vector<Series> dz(batch.count(), Series(order));
    TraceCorrection<> ez(order, limits.thermal_compensated_sums && limits.sector_blocks);
    std::vector<TraceCorrection<>> edz(dz.size(), ez);
    std::size_t largest = 0, peak = 0;
    // Skip scalar contractions only. Even a forbidden trace may require
    // nonzero matrix recurrences to obtain subsequent field powers.
    auto blocks = trace_blocks(h, ops, limits.sector_blocks, [&](const Sparse &block, const Operators &local) {
        auto size = std::size_t(block.rows());
        largest = std::max(largest, size);
        const auto budget = batch.local ? batch.workspace_bytes : limits.dense_bytes_per_worker();
        const bool higher = batch.field_order > 2 && !local.empty();
        const Contractions plan(batch, local, skip);
        const auto buffers = trace_buffers(local.size(), plan.count, batch.field_order);
        const auto bytes = local_detail::square_workspace(
            size, buffers * sizeof(Complex), budget, "thermal derivative");
        peak = std::max(peak, bytes);
        if (higher)
            field_moments(block, local.front().second, z, dz, ez, edz, scale,
                          limits.thermal_half_powers, skip.front());
        else
            moments(block, local, plan, z, dz, ez, edz, scale, limits.thermal_half_powers, skip);
    });
    // First sum the traces of *all* sectors, then differentiate log Z.
    ez.finish(z.c);
    for (std::size_t j = 0; j < dz.size(); ++j)
        edz[j].finish(dz[j].c);
    if (batch.field_order > 2) {
        std::vector<std::vector<Real>> rows;
        rows.push_back(std::move(z.c));
        for (auto &s : dz)
            rows.push_back(std::move(s.c));
        auto result = formal::field_log(std::move(rows));
        z.c = std::move(result.front());
        for (std::size_t j = 0; j < dz.size(); ++j)
            dz[j].c = std::move(result[j + 1]);
        return {std::move(z), std::move(dz), largest, blocks, peak};
    }
    auto inverse = reciprocal(z);
    for (auto &s : dz)
        s = s * inverse;
    batch.each_pair([&](auto i, auto j, auto index) {
        dz[index] = dz[index] - dz[i] * dz[j];
    });
    return {logarithm(z), std::move(dz), largest, blocks, peak};
}

SymmetryInfo plan(const Prepared &p, const Batch *sources, TracePlan &rules, const Limits &limits) {
    if (!sources && !symmetry_detail::enabled(limits))
        return symmetry_detail::spin_plan(p, limits, "thermal", false);
    Limits l = limits;
    if (!l.symmetry)
        l.symmetry = std::make_shared<SymmetryRequest>();
    symmetry_detail::Input in(p);
    in.thermal = true;
    if (rules.zeros && !l.symmetry->inspect_only)
        in.internal = [&](const SymmetryAction &u) { rules.consider(p, sources, u); };
    if (!sources)
        return symmetry_detail::verify(in, l, "thermal");
    const auto &batch = *sources;
    in.local = batch.local;
    if (in.local)
        in.interactions = int(in.local->terms.size());
    // Keep only operations preserving each summed source separately.
    for (int k = 0; k < int(p.terms.size()); ++k) {
        const auto &sites = p.terms[k].sites;
        Vec3 center = Vec3::Zero();
        for (auto site : sites)
            center += p.model->atoms[site.basis].position + symmetry_detail::vec(site.cell);
        center /= Real(sites.size());
        int marker = in.local && k >= in.interactions ? k : -1;
        for (const auto &[id, q] : batch.sources[k])
            in.sources.push_back({{int(id), k}, sites, center, q, marker, true});
    }
    return symmetry_detail::verify(in, l, in.local ? "local" : "thermal");
}

ThermalResult local_response(const CompiledModel &cm, const LocalRequest &request,
                             std::size_t order, Progress progress) {
    Batch b;
    b.local = &cm;
    b.field_order = request.field_order;
    auto l = request.limits;
    l.thermal_graphs = l.high_field_graphs;
    l.sector_blocks = request.split_components;
    b.workspace_bytes = request.max_local_workspace_bytes / std::size_t(l.threads);
    if (!b.workspace_bytes)
        throw std::length_error("thermal workspace budget too small");
    // The product basis uses the actual block dimensions. No spin algebra
    // or exchange-only selection rule is applied to the block operators.
    auto m = cm.geometry();
    for (std::size_t i = 0; i < cm.model.sites.size(); ++i)
        m.atoms[i].twice_spin = cm.model.sites[i].dimension() - 1;
    Prepared p;
    p.model = &m;
    std::map<std::vector<Site>, std::size_t> rows;
    auto add = [&](const std::vector<Site> &sites, Matrix h) {
        rows.emplace(sites, p.terms.size());
        p.terms.push_back({-1, sites, h, Matrix::Zero(h.rows(), h.cols())});
        b.sources.emplace_back();
    };
    for (const auto &term : cm.terms)
        add(term.sites, term.dense(request.max_local_workspace_bytes));
    for (const auto &probe : request.thermal_observables) {
        auto k = b.names.size();
        add_name(b, probe.name);
        for (const auto &component : probe.components) {
            auto op = local_detail::rotate_component(cm, component, m.dimension);
            if (op.sites.size() == 2 && op.sites[1] < op.sites[0]) {
                auto &a = op.sites[0], &z = op.sites[1];
                std::swap(a, z);
                z.cell = z.cell - a.cell;
                a.cell = {};
                for (auto &f : op.factors)
                    std::swap(f.left, f.right);
            }
            Matrix q = op.dense(request.max_local_workspace_bytes);
            if (exact_zero(q))
                continue;
            if (!rows.contains(op.sites))
                add(op.sites, Matrix::Zero(q.rows(), q.cols()));
            auto &row = b.sources[rows.at(op.sites)];
            auto [it, fresh] = row.try_emplace(k, q);
            if (!fresh)
                it->second += q;
        }
    }
    b.select(request.thermal_pairs);
    metadata(p, b);
    return expand(p, &b, order, l, std::move(progress));
}
} // namespace thermal_detail

ThermalResult thermal_response(const Model &m, const std::vector<Observable> &observables,
                               std::size_t order, Limits limits, Progress progress, std::size_t field_order,
                               ThermalPairs pairs) {
    if (observables.empty() && !limits.abstract_graphs)
        throw std::invalid_argument("thermal observables must be nonempty");
    auto p = prepare_high_temperature(m, {});
    thermal_detail::Batch batch;
    batch.field_order = field_order;
    // Inventory each support once. An operator may introduce a term even
    // when the physical field or exchange is exactly zero on that support.
    std::map<int, std::size_t> terms;
    for (std::size_t i = 0; i < p.terms.size(); ++i) {
        const auto &t = p.terms[i];
        terms.emplace(t.model_bond >= 0 ? t.model_bond : -1 - t.sites.front().basis, i);
    }
    batch.sources.resize(p.terms.size());
    for (const auto &q : observables) {
        if (!q.enabled)
            throw std::invalid_argument("disabled thermal observable");
        const auto channel = batch.names.size();
        thermal_detail::add_name(batch, q.name);
        q.validate(m);
        auto add = [&](int key, const Matrix &op) {
            if (exact_zero(op))
                return;
            auto [it, fresh] = terms.try_emplace(key, p.terms.size());
            if (fresh) {
                if (key < 0) {
                    const int a = -1 - key;
                    p.terms.push_back({-1, {{Cell{}, a}}, p.onsite[a], op});
                } else {
                    const auto &b = m.bonds[key];
                    p.terms.push_back(
                        {key, {{Cell{}, b.a}, {b.displacement, b.b}}, p.bond_h[key], op});
                }
                batch.sources.emplace_back();
            }
            batch.sources[it->second].emplace(channel, op);
        };
        for (int i = 0; i < int(q.onsite.size()); ++i)
            add(-1 - i, q.onsite[i]);
        for (int i = 0; i < int(q.bonds.size()); ++i)
            add(i, q.bonds[i]);
    }
    batch.select(pairs);
    thermal_detail::metadata(p, batch);
    return thermal_detail::expand(p, &batch, order, limits, std::move(progress));
}
} // namespace glc
