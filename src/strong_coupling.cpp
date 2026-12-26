#include "strong_coupling.hpp"
#include "local_bridge.hpp"
#include "local_graphs.hpp"
#include "local_subsets.hpp"
#include <bit>
#include <chrono>
#include <numeric>

namespace glc::strong {
Real transition_error(const Problem &p, const FactoredOperator &op) {
    if (!p.clean_rotation[op.sites.front().basis] && !p.clean_rotation[op.sites.back().basis])
        return 0;
    // A strong interaction must not set the noise floor for a much
    // weaker term sharing its support. Err on the side of more paths.
    Real scale = std::numeric_limits<Real>::infinity();
    for (const auto &f : op.factors) {
        Real size = std::abs(f.c) * f.left.dense().norm();
        if (op.sites.size() == 2)
            size *= f.right.dense().norm();
        if (size > 0)
            scale = std::min(scale, size);
    }
    return std::isfinite(scale) ? rotation_error(scale) : 0;
}

namespace {
using Rows = std::vector<Grid>;
using Poly = std::vector<Matrix>;
using namespace local_detail;

// A small physical matrix element may be resolved at low temperature
// even in a block with a much larger spectator level. If the input
// already spans half the significand, keep every transition. Inspect
// real and imaginary parts separately, before any basis change.
struct InputRange {
    Real low = std::numeric_limits<Real>::infinity(), high = 0;
    void add(const Matrix &m, Complex weight = 1) {
        for (int i = 0; i < m.size(); ++i) {
            auto z = weight * m(i);
            for (Real x : {std::abs(z.real()), std::abs(z.imag())})
                if (x > 0) {
                    low = std::min(low, x);
                    high = std::max(high, x);
                }
        }
    }
    bool separated() const {
        return low < std::sqrt(std::numeric_limits<Real>::epsilon()) * high;
    }
};

bool allow_cleanup(const OperatorModel &model) {
    auto separated = [](const Matrix &m) {
        InputRange range;
        range.add(m);
        return range.separated();
    };
    for (const auto &s : model.sites) {
        if (separated(s.h0) || separated(s.v))
            return false;
        for (const auto &[name, op] : s.operators)
            if (separated(op))
                return false;
    }
    return true;
}

Jet site_trace(const std::vector<Real> &e, const Matrix &q, Real t) {
    Sum total;
    for (int i = 0; i < int(e.size()); ++i) {
        Real p = std::exp(-t * e[i]);
        Jet x{p, -p * e[i], p * e[i] * e[i]};
        if (q.size()) {
            x.s = t * p * q(i, i).real();
            x.ss = t * t * p * std::norm(q(i, i));
            for (int j = i + 1; j < int(e.size()); ++j) {
                Real u = t * (e[j] - e[i]);
                x.ss += 2 * t * t * p * std::norm(q(i, j)) * (u == 0 ? 1 : -std::expm1(-u) / u);
            }
        }
        total.add(x);
    }
    return total.get();
}

bool is_conserved(const Problem &p) {
    for (auto &q : p.q)
        for (int i = 0; i < q.rows(); ++i)
            for (int j = 0; j < q.cols(); ++j)
                if (i != j && q(i, j) != Complex{})
                    return false;
    for (auto &op : p.model.terms) {
        const auto &q = p.q[op.sites.front().basis];
        const auto &w = p.q[op.sites.back().basis];
        const int d = q.rows();
        const Real a = p.charge_error[op.sites.front().basis];
        const Real b = p.charge_error[op.sites.back().basis];
        const bool conserved = transitions(p, op, [&](int i, int j, Complex) {
            const Real left = (q(i % d, i % d) - q(j % d, j % d)).real();
            const Real right = (w(i / d, i / d) - w(j / d, j / d)).real();
            const Real error = (left ? a : 0) + (right ? b : 0);
            return std::abs(left + right) <= error;
        });
        if (!conserved)
            return false;
    }
    return true;
}

void check_dimension(const Problem &p, const Support &g, Stats &st) {
    std::size_t d = 1;
    for (int a : g.basis) {
        std::size_t size = p.energy[a].size();
        if (d > p.r.limits.max_states.value_or(SIZE_MAX) / size)
            throw std::length_error("product dimension exceeds max_states");
        d *= size;
    }
    st.dimension = d;
}

// Ordinary lambda-series log, applied to the entire source-dependent
// normalized trace. Each element carries two beta and two source derivatives.
void logarithm(Rows &z) {
    Rows r = z;
    for (int i = 1; i < int(z.size()); ++i)
        for (std::size_t t = 0; t < z[i].size(); ++t) {
            Sum s;
            s.add(r[i][t]);
            for (int k = 1; k < i; ++k)
                s.add(z[k][t] * r[i - k][t] * (-Real(k) / i));
            z[i][t] = s.get();
        }
    std::fill(z[0].begin(), z[0].end(), Jet{});
}

Rows dense(const Problem &p, const Support &g, Stats &st) {
    const int n = p.r.order, marks = p.r.source ? 2 : 0, width = marks + 1;
    const int len = (n + 1) * width;
    const auto size = st.dimension;
    const auto unit = sizeof(Complex) * (4 * len + 8);
    if (size > std::size_t(INT_MAX) || size > p.budget / unit / size)
        throw std::length_error("dense exponential exceeds max_local_workspace_bytes");
    st.memory = size * size * unit;
    int d = int(size);
    Matrix h = Matrix::Zero(d, d), v = h, q = h;
    std::vector<int> stride, dim;
    int a = 1;
    for (int k : g.basis) {
        stride.push_back(a);
        int b = p.energy[k].size();
        dim.push_back(b);
        for (int i = 0; i < d; ++i) {
            int col = i / a % b;
            h(i, i) += p.energy[k][col];
            if (marks)
                for (int j = 0; j < b; ++j)
                    q(i + (j - col) * a, i) -= p.q[k](j, col);
        }
        a *= b;
    }
    for (auto [u, w, id] : g.edges) {
        const auto &op = p.model.terms[id];
        const int r = dim[u];
        for (int i = 0; i < d; ++i) {
            int l = i / stride[u] % r, k = w < 0 ? 0 : i / stride[w] % dim[w];
            for (auto [row, value] : op.column(l + r * k)) {
                int j = i + stride[u] * (row % r - l);
                if (w >= 0)
                    j += stride[w] * (row / r - k);
                v(j, i) += value;
            }
        }
    }
    auto norm = [](const Matrix &a) { return a.cwiseAbs().colwise().sum().maxCoeff(); };
    const Real scale = norm(h) + norm(v) + norm(q);
    auto apply = [&](const Poly &u, Poly &out) {
        for (int i = 0; i < len; ++i) {
            out[i].noalias() = h * u[i];
            if (i >= width)
                out[i].noalias() += v * u[i - width];
            if (i % width)
                out[i].noalias() += q * u[i - 1];
        }
    };
    Rows result(n + 1, Grid(p.r.betas.size()));
    for (std::size_t t = 0; t < p.r.betas.size(); ++t) {
        Real step = p.r.betas[t];
        int halves = 0;
        while (step * scale > 0.25L) {
            step *= 0.5L;
            ++halves;
        }
        Poly u(len, Matrix::Zero(d, d)), power = u, temp = u;
        power[0].setIdentity();
        u[0] = power[0];
        // Norm of the short-step generator <= 1/4. Retain extra orders
        // beyond the last requested source/interaction monomial.
        for (int k = 1; k <= 20 + n + marks; ++k) {
            apply(power, temp);
            for (int i = 0; i < len; ++i) {
                power[i] = temp[i] * (-step / k);
                u[i] += power[i];
            }
        }
        for (int k = 0; k < halves; ++k) {
            for (auto &m : temp)
                m.setZero();
            for (int i = 0; i < len; ++i)
                for (int j = 0; j + i < len; ++j)
                    if (i % width + j % width < width)
                        temp[i + j].noalias() += u[i] * u[j];
            temp.swap(u);
        }
        apply(u, power);
        apply(power, temp);
        auto trace = [](const Matrix &m) {
            auto x = m.trace();
            if (std::abs(x.imag()) > 1e-12L * (1 + m.diagonal().cwiseAbs().sum()))
                throw std::runtime_error("nonreal dense strong-coupling trace");
            return x.real();
        };
        Jet factor;
        for (int i = 0; i <= n; ++i) {
            int k = i * width;
            Jet x{trace(u[k]), -trace(power[k]), trace(temp[k])};
            if (marks) {
                x.s = trace(u[k + 1]);
                x.ss = 2 * trace(u[k + 2]);
            }
            if (!k)
                factor = x.inverse();
            result[i][t] = x * factor;
        }
    }
    logarithm(result);
    return result;
}
struct Job {
    Cluster cluster;
    Support support;
    std::size_t multiplicity = 0;
    Stats stats;
    Rows raw, linked;
};

Support make_graph(const CompiledModel &m, const Cluster &c, const std::vector<Site> &sites) {
    Support g;
    for (auto a : sites)
        g.basis.push_back(a.basis);
    for (auto i : c) {
        auto index = [&](Site s) {
            s.cell = s.cell + i.origin;
            return int(std::lower_bound(sites.begin(), sites.end(), s) - sites.begin());
        };
        auto &op = m.terms[i.term];
        g.edges.push_back(
            {index(op.sites[0]), op.sites.size() == 1 ? -1 : index(op.sites[1]), i.term});
    }
    return g;
}

// Each support is an idempotent tag. Multiplication takes the union
// of the tags, including overlap when a link occurs more than once.
// R is Z divided by the source-dependent product of one-block traces.
// lambda R' = (lambda W') R, W=log R. Disconnected R factorizes.
void subtract(Job &job, const Prepared &graph, const std::map<Cluster, int> &ids,
              const std::vector<Job> &jobs, const Problem &p) {
    const auto &c = job.cluster;
    int n = p.r.order, all = (1 << c.size()) - 1;
    auto nt = p.r.betas.size();
    auto id = [&](Cluster v) { return ids.at(canonicalize(graph, std::move(v)).terms); };
    job.linked = job.raw;
    if (p.r.dense) {
        for (const auto &child : local_children(graph, c)) {
            const auto &other = jobs[id(child)].linked;
            for (int k = 0; k <= n; ++k)
                for (std::size_t t = 0; t < nt; ++t)
                    job.linked[k][t] = job.linked[k][t] - other[k][t];
        }
        for (int k = 0; k < int(c.size()); ++k)
            for (auto &j : job.linked[k]) {
                Real r = std::max(
                    {std::abs(j.v), std::abs(j.b), std::abs(j.bb), std::abs(j.s), std::abs(j.ss)});
                job.stats.forbidden = std::max(job.stats.forbidden, r);
                j = {};
            }
        return;
    }
    if ((n + 1) * nt * sizeof(Jet) * (all + 1) > p.r.limits.max_support_workspace_bytes)
        throw std::length_error("support convolution exceeds max_support_workspace_bytes");
    std::vector<int> neighbors(c.size());
    for (std::size_t i = 0; i < c.size(); ++i)
        for (std::size_t j = 0; j < c.size(); ++j) {
            auto a = job.support.edges[i], b = job.support.edges[j];
            if (a.u == b.u || a.u == b.v || (a.v >= 0 && (a.v == b.u || a.v == b.v)))
                neighbors[i] |= 1 << j;
        }
    std::vector<int> connected(all + 1, -1);
    std::vector<const Rows *> raw(all + 1);
    std::vector<Rows> products(all + 1);
    for (int mask = 1; mask <= all; ++mask) {
        int first = mask & -mask, todo = first;
        while (todo) {
            int more = neighbors[std::countr_zero(unsigned(todo))] & mask & ~first;
            todo = (todo & (todo - 1)) | more;
            first |= more;
        }
        if (first == mask) {
            Cluster sub;
            for (int i = mask; i; i &= i - 1)
                sub.push_back(c[std::countr_zero(unsigned(i))]);
            int index = id(sub);
            connected[mask] = index;
            raw[mask] = &jobs[index].raw;
        } else {
            int rest = mask ^ first;
            auto &prod = products[mask];
            prod.assign(n + 1, Grid(nt));
            for (int k = std::popcount(unsigned(first)); k <= n; ++k)
                for (int l = std::popcount(unsigned(rest)); k + l <= n; ++l)
                    for (std::size_t t = 0; t < nt; ++t)
                        prod[k + l][t] = prod[k + l][t] + (*raw[first])[k][t] * (*raw[rest])[l][t];
            raw[mask] = &prod;
        }
    }
    for (int degree = c.size(); degree <= n; ++degree) {
        std::vector<Sum> sum(nt);
        for (std::size_t t = 0; t < nt; ++t)
            sum[t].add(job.raw[degree][t]);
        for (int d = 1; d <= all; ++d)
            if (connected[d] >= 0) {
                auto &child = jobs[connected[d]].linked;
                for (int overlap = d;; overlap = (overlap - 1) & d) {
                    int f = (all ^ d) | overlap;
                    if (f)
                        for (int k = std::popcount(unsigned(d));
                             k + std::popcount(unsigned(f)) <= degree; ++k)
                            for (std::size_t t = 0; t < nt; ++t)
                                sum[t].add(child[k][t] * (*raw[f])[degree - k][t] *
                                           (-Real(k) / degree));
                    if (!overlap)
                        break;
                }
            }
        for (std::size_t t = 0; t < nt; ++t)
            job.linked[degree][t] = sum[t].get();
    }
}
} // namespace

Result solve(OperatorModel input, const Request &r, Progress progress) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto model = compile_thermal_product(std::move(input), r.limits.max_dense_workspace_bytes);
    Problem p{r, model, {}, {}, {}, {}, {}};
    Result out;
    out.spins = model.physical_spins;
    auto nt = r.betas.size();
    auto cap = r.limits.max_support_workspace_bytes;
    const int n = r.order;
    out.pressure.assign(n + 1, Grid(nt));
    out.stats.resize(n + 1);
    const bool cleanup = !r.dense && r.limits.selection_rules && allow_cleanup(model.model);
    for (auto &f : model.frames) {
        const auto &h = model.model.sites[p.energy.size()].h0;
        p.clean_rotation.push_back(cleanup && !h.isDiagonal(0));
        auto &levels = p.energy.emplace_back();
        for (auto e : f.energies)
            levels.push_back(e.real() - f.energies[0].real());
        if (r.source)
            p.q.emplace_back(Matrix::Zero(levels.size(), levels.size()));
        else
            p.q.emplace_back();
    }
    if (r.source) {
        std::vector<InputRange> sources(model.frames.size());
        for (const auto &piece : r.source->components) {
            auto &op = piece.op;
            if (op.sites.size() != 1)
                throw std::invalid_argument("strong_coupling requires block-local sources");
            int a = op.sites.front().basis;
            for (const auto &f : op.factors) {
                sources[a].add(f.left.dense(), f.c);
                p.q[a] += f.c * model.rotate(a, f.left.dense());
            }
        }
        for (auto &q : p.q) {
            if (!q.allFinite() || (q - q.adjoint()).norm() > 1e-13L * q.norm())
                throw std::invalid_argument("expected a Hermitian probe");
            q = ((q + q.adjoint()) * Real(.5)).eval();
            out.infinite_mean += q.trace().real() / q.rows();
            auto a = p.charge_error.size();
            Real floor = p.clean_rotation[a] && !sources[a].separated() ? rotation_error(q.norm()) : 0;
            p.charge_error.push_back(floor);
            if (floor)
                for (int j = 0; j < q.cols(); ++j)
                    for (int i = 0; i < q.rows(); ++i)
                        if (i != j && std::abs(q(i, j)) <= floor)
                            q(i, j) = 0;
        }
        out.conserved = p.conserved =
            !r.dense && r.limits.thermal_scalar_sources && is_conserved(p);
    }
    for (std::size_t a = 0; a < model.frames.size(); ++a) {
        Real shift = model.frames[a].energies[0].real();
        auto &z = p.sites.emplace_back();
        for (std::size_t t = 0; t < nt; ++t) {
            Real b = r.betas[t];
            z.push_back(site_trace(p.energy[a], p.q[a], b));
            out.pressure[0][t] = out.pressure[0][t] + z.back().log() - Jet{b * shift, shift};
        }
    }
    auto geometry = model.geometry();
    Prepared graph;
    graph.model = &geometry;
    for (auto &term : model.terms)
        graph.terms.push_back({-1, term.sites, {}, {}});
    out.bridges = p.bridges = !r.dense && r.limits.selection_rules && odd_bridge_factors(model);
    // Thermal HTE prefix tests use an infinite-temperature trace.
    // They aren't applicable to a product of Gibbs states.
    auto limits = r.limits;
    limits.selection_rules = false;
    limits.thermal_defer_sources = false;
    auto clusters = enumerate_clusters(graph, n, limits, {});
    LocalGraphs colors(model);
    std::map<GraphKey, int> keys;
    std::map<Cluster, int> ids;
    std::vector<Job> jobs;
    std::size_t used = (n + 1) * nt * sizeof(Jet) * 3;
    if (used > cap)
        throw std::length_error("strong output exceeds max_support_workspace_bytes");
    for (auto &c : clusters) {
        auto sites = cluster_sites(graph, c);
        int index = jobs.size();
        if (limits.high_field_graphs)
            index = keys.try_emplace(colors(c, sites).key, index).first->second;
        if (index == int(jobs.size())) {
            Job job;
            job.support = make_graph(model, c, sites);
            job.cluster = c;
            jobs.push_back(std::move(job));
            used += sizeof(Job) + 2 * (n + 1) * (sizeof(Grid) + nt * sizeof(Jet)) + 1024;
            ++out.stats[c.size()].graphs;
        }
        used += 160 + 2 * c.size() * sizeof(Instance);
        if (used > cap)
            throw std::length_error(
                "strong coupling catalogue exceeds max_support_workspace_bytes");
        ids.emplace(c, index);
        ++jobs[index].multiplicity;
        ++out.stats[c.size()].placements;
    }
    if (!jobs.empty() &&
        (n + 1) * nt * sizeof(Jet) * (std::size_t(1) << jobs.back().cluster.size()) > cap - used)
        throw std::length_error("strong subtraction exceeds max_support_workspace_bytes");
    // An odd endpoint has zero one-point function on the detached
    // component for any values of the other coupling variables.
    std::vector<int> active;
    for (int i = 0; i < int(jobs.size()); ++i) {
        auto &j = jobs[i];
        if (p.bridges && bridge_minimum(graph, j.cluster, bool(r.source)) > std::size_t(n)) {
            ++j.stats.skipped;
            j.raw.assign(n + 1, Grid(nt));
        } else
            active.push_back(i);
    }
    out.workers = std::max(1, std::min(int(active.size()), limits.threads));
    p.budget = limits.max_dense_workspace_bytes / out.workers;
    if (r.dense) {
        std::size_t largest = 0;
        for (int i : active) {
            auto &j = jobs[i];
            check_dimension(p, j.support, j.stats);
            auto d = j.stats.dimension;
            auto unit = sizeof(Complex) * (4 * (n + 1) * (r.source ? 3 : 1) + 8);
            if (d > limits.max_dense_workspace_bytes / unit / d)
                throw std::length_error("dense support of " + std::to_string(j.cluster.size()) +
                                        " links at order " + std::to_string(n) +
                                        " exceeds max_local_workspace_bytes");
            largest = std::max(largest, d * d * unit);
        }
        if (largest)
            out.workers =
                std::min<std::size_t>(out.workers, limits.max_dense_workspace_bytes / largest);
        p.budget = limits.max_dense_workspace_bytes / out.workers;
    }
    auto prepared = Clock::now();
    out.preparation = std::chrono::duration<double>(prepared - start).count();
    // Report the same (support size, placement count) as enumeration,
    // but only once that size has actually been traced. Call back on the
    // caller's thread, after any serial retries. Without a callback let
    // workers take jobs across all sizes in a single dynamic schedule.
    std::vector<std::exception_ptr> failures(active.size());
    const auto share = p.budget;
    int first = 0;
    for (int size = progress ? 1 : n; size <= n && size > 0; ++size) {
        int last = first;
        while (last < int(active.size()) && int(jobs[active[last]].cluster.size()) <= size)
            ++last;
        p.budget = share;
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(out.workers)
#endif
        for (int i = first; i < last; ++i) {
            auto &j = jobs[active[i]];
            try {
                check_dimension(p, j.support, j.stats);
                j.raw = r.dense ? dense(p, j.support, j.stats) : paths(p, j.support, j.stats);
            } catch (...) {
                failures[i] = std::current_exception();
            }
        }
        for (int i = first; i < last; ++i)
            if (failures[i]) {
                try {
                    std::rethrow_exception(failures[i]);
                } catch (const std::length_error &) {
                    // A transition table can fit alone but exceed its worker share.
                    // Retry after the parallel region with the entire workspace.
                    if (out.workers == 1 || r.dense)
                        continue;
                    auto &j = jobs[active[i]];
                    p.budget = limits.max_dense_workspace_bytes;
                    try {
                        j.stats = {};
                        j.stats.retries = 1;
                        check_dimension(p, j.support, j.stats);
                        j.raw = paths(p, j.support, j.stats);
                        failures[i] = nullptr;
                    } catch (...) {
                        failures[i] = std::current_exception();
                    }
                } catch (...) {
                }
            }
        for (int i = first; i < last; ++i)
            if (failures[i]) {
                try {
                    std::rethrow_exception(failures[i]);
                } catch (const std::exception &e) {
                    throw std::runtime_error("strong_coupling order " + std::to_string(n) +
                                             ", support " + std::to_string(active[i]) + " (" +
                                             std::to_string(jobs[active[i]].cluster.size()) +
                                             " weak links): " + e.what());
                }
            }
        if (progress && out.stats[size].placements)
            progress(size, out.stats[size].placements);
        first = last;
    }
    auto traced = Clock::now();
    out.traces = std::chrono::duration<double>(traced - prepared).count();
    std::vector<std::vector<Sum>> total(n + 1, std::vector<Sum>(nt));
    for (auto &job : jobs) {
        if (job.stats.skipped)
            job.linked = job.raw;
        else
            subtract(job, graph, ids, jobs, p);
        auto &dst = out.stats[job.cluster.size()];
        auto &s = job.stats;
        dst.skipped += s.skipped;
        dst.splits += s.splits;
        dst.words += s.words;
        dst.paths += s.paths;
        dst.tables += s.tables;
        dst.hits += s.hits;
        dst.high_water = std::max(dst.high_water, s.high_water);
        dst.retries += s.retries;
        dst.memory = std::max(dst.memory, s.memory);
        dst.dimension = std::max(dst.dimension, s.dimension);
        dst.forbidden = std::max(dst.forbidden, s.forbidden);
        for (int k = 1; k <= n; ++k)
            for (std::size_t t = 0; t < nt; ++t)
                total[k][t].add(job.linked[k][t] * job.multiplicity);
    }
    for (int k = 1; k <= n; ++k)
        for (std::size_t t = 0; t < nt; ++t)
            out.pressure[k][t] = total[k][t].get();
    out.subtraction = std::chrono::duration<double>(Clock::now() - traced).count();
    return out;
}
} // namespace glc::strong
