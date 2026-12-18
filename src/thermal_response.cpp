#include "thermal_response.hpp"
#include "exact_zero.hpp"
#include "formal.hpp"
#include "local_space.hpp"
#include "symmetry_internal.hpp"
#include "thermal_blocks.hpp"
#include "thermal_leaf_bound.hpp"
#include "thermal_path.hpp"
#include "thermal_product.hpp"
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
            if (ops.size() > 1)
                term.q.setIdentity(); // conservative on both legs
            if (term.model_bond >= 0)
                p.q_bonds[term.model_bond] = term.q;
        }
    }
}

std::size_t pair_index(std::size_t i, std::size_t j, std::size_t n) {
    return n + i * (2 * n - i + 1) / 2 + j - i;
}

// X_j = [s^j] (-H+sQ)^k. Left multiplication adds the next operator
// in every possible position as k increases. Tr(X_i Y_j) is a Frobenius
// contraction because each coefficient of a Hermitian power is Hermitian.
void field_moments(const Sparse &h, const Sparse &q, Series &z, std::vector<Series> &dz,
                   TraceCorrection<> &ez, std::vector<TraceCorrection<>> &edz,
                   const std::vector<Real> &scale, bool half) {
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
            if (!half)
                add(k, j, checked_real(y[j].trace(), "thermal field trace"));
        }
        if (half) {
            auto contract = [&](std::size_t n, const auto &right, std::size_t right_degree) {
                for (std::size_t i = 0; i <= top; ++i)
                    for (std::size_t j = 0; j <= std::min(degree - i, right_degree); ++j)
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
void moments(const Sparse &h, const std::vector<std::pair<std::size_t, Sparse>> &ops,
             std::size_t channels, Series &z, std::vector<Series> &dz, TraceCorrection<> &ez,
             std::vector<TraceCorrection<>> &edz, const std::vector<Real> &scale, bool half) {
    const int d = h.rows();
    const std::size_t order = z.order();
    Matrix p = Matrix::Identity(d, d);
    std::vector<Matrix> deriv(ops.size(), Matrix::Zero(d, d)), b(ops.size());
    auto product = [](const Matrix &left, const Matrix &hermitian) {
        return std::real(left.cwiseProduct(hermitian.conjugate()).sum());
    };
    auto trace_product = [](const Sparse &a, const Matrix &b) {
        Complex value = 0;
        for (int col = 0; col < a.outerSize(); ++col)
            for (Sparse::InnerIterator it(a, col); it; ++it)
                value += it.value() * b(col, it.row());
        return checked_real(value, "mixed thermal trace");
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
        ez.add(z.c, n,
               scale[n] * (half ? product(p, next) : checked_real(next.trace(), "thermal trace")));
        for (std::size_t i = 0; i < ops.size(); ++i) {
            auto &[a, q] = ops[i];
            // In the half-power route the previous even contraction
            // already computed Q_i P_k. Only Q_i P_0 needs initialization.
            if (!half)
                b[i].noalias() = q * p;
            else if (k == 0)
                b[i] = q;
            edz[a].add(
                dz[a].c, n,
                n * scale[n] *
                    (half ? product(b[i], p) : checked_real(b[i].trace(), "thermal source")));
            for (std::size_t j = i; j < ops.size(); ++j) {
                auto index = pair_index(a, ops[j].first, channels);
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
                edz[a].add(dz[a].c, n + 1, (n + 1) * scale[n + 1] * product(b[i], next));
                for (std::size_t j = i; j < ops.size(); ++j) {
                    const auto index = pair_index(a, ops[j].first, channels);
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
} // namespace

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
            auto s = thermal_path_series(p, c, order, next, {&left, &right});
            if (!s)
                return {};
            auto &entry = result[pair_index(std::min(i, j), std::max(i, j), batch.names.size())];
            entry = entry + (i == j ? 2.L : 1.L) * *s;
        }
    return result;
}

Trace trace(const Prepared &p, const Batch &batch, const Cluster &c, const Basis &basis,
            std::size_t order, const Limits &limits, WorkTimer &timer) {
    using Entries = std::vector<Eigen::Triplet<Complex>>;
    const auto n = batch.names.size();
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
    std::vector<Real> scale(order + 1, 1.L / d);
    for (std::size_t k = 1; k <= order; ++k)
        scale[k] = scale[k - 1] / k;
    Series z(order, 1);
    std::vector<Series> dz(batch.count(), Series(order));
    TraceCorrection<> ez(order, limits.thermal_compensated_sums && limits.sector_blocks);
    std::vector<TraceCorrection<>> edz(dz.size(), ez);
    std::size_t largest = 0, peak = 0;
    auto blocks = trace_blocks(h, ops, limits.sector_blocks, [&](const Sparse &block, const Operators &local) {
        auto size = std::size_t(block.rows());
        largest = std::max(largest, size);
        const auto budget = batch.local ? batch.workspace_bytes : limits.dense_bytes_per_worker();
        const bool higher = batch.field_order > 2 && !local.empty();
        const auto buffers = higher ? 2 * (batch.field_order + 1) + 2 : 5 + 3 * local.size();
        const auto bytes = local_detail::square_workspace(
            size, buffers * sizeof(Complex), budget, "thermal derivative");
        peak = std::max(peak, bytes);
        if (higher)
            field_moments(block, local.front().second, z, dz, ez, edz, scale,
                          limits.thermal_half_powers);
        else
            moments(block, local, n, z, dz, ez, edz, scale, limits.thermal_half_powers);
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
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i; j < n; ++j) {
            auto &s = dz[pair_index(i, j, n)];
            s = s - dz[i] * dz[j];
        }
    return {logarithm(z), std::move(dz), largest, blocks, peak};
}

SymmetryInfo plan(const Prepared &p, const Batch &batch, const Limits &limits) {
    Limits l = limits;
    if (!l.symmetry)
        l.symmetry = std::make_shared<SymmetryRequest>();
    symmetry_detail::Input in(p);
    in.thermal = true;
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
    metadata(p, b);
    return expand(p, &b, order, l, std::move(progress));
}
} // namespace thermal_detail

ThermalResult thermal_response(const Model &m, const std::vector<Observable> &observables,
                               std::size_t order, Limits limits, Progress progress, std::size_t field_order) {
    if (observables.empty())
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
    thermal_detail::metadata(p, batch);
    return thermal_detail::expand(p, &batch, order, limits, std::move(progress));
}
} // namespace glc
