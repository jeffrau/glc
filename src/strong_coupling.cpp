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

// For a fixed permutation P, solve for U = diag(signs) P in the
// physical basis. Every nonzero entry fixes a relative sign, including
// complex entries inside a degenerate multiplet. No tolerance is used.
bool signed_conjugation(const LocalSystem &s, const std::vector<const Matrix *> &odd,
                        bool reverse) {
    const int d = s.dimension();
    std::vector<int> parent(d), sign(d, 1), size(d, 1);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int i) {
        int value = 1;
        while (parent[i] != i) {
            value *= sign[i];
            i = parent[i];
        }
        return std::pair{i, value};
    };
    auto impose = [&](const Matrix &x, int character) {
        for (int j = 0; j < d; ++j)
            for (int i = j; i < d; ++i) {
                if (x(i, j) != std::conj(x(j, i)))
                    return false;
                Complex a = x(i, j);
                Complex b =
                    Real(character) * std::conj(reverse ? x(d - 1 - i, d - 1 - j) : x(i, j));
                if (a == Complex{} && b == Complex{})
                    continue;
                if (a != b && a != -b)
                    return false;
                auto [u, l] = root(i);
                auto [v, r] = root(j);
                int rel = a == b ? l * r : -l * r;
                if (u == v) {
                    if (rel < 0)
                        return false;
                } else {
                    if (size[u] > size[v])
                        std::swap(u, v);
                    parent[u] = v;
                    size[v] += size[u];
                    sign[u] = rel;
                }
            }
        return true;
    };
    if (!impose(s.h0, 1))
        return false;
    for (auto *x : odd)
        if (!impose(*x, -1))
            return false;
    return true;
}

// Each block may use a different U. Together with ONE global conjugation
// they preserve every real product of two odd Hermitian operators. For
// any detached Gibbs trace Tr(A exp(-beta H)), Hermiticity makes the
// trace real and the antiunitary maps it to minus its conjugate. This
// kills a singly used bridge after summing the ordered insertions, never
// an individual ordered word. Apply before rotating or cleaning factors.
bool antiunitary_bridges(const CompiledModel &m) {
    if (m.terms.empty())
        return false;
    for (const auto &op : m.terms)
        if (op.sites.size() != 2)
            return false;
    const auto &sites = m.model.sites;
    std::vector<std::vector<const Matrix *>> ends(sites.size());
    for (const auto &op : m.model.products) {
        if (op.coefficient == Complex{})
            continue;
        if (op.coefficient.imag() || (op.a == op.b && op.delta == Cell{}))
            return false;
        ends[op.a].push_back(&sites[op.a].operators.at(op.left));
        ends[op.b].push_back(&sites[op.b].operators.at(op.right));
    }
    for (std::size_t i = 0; i < sites.size(); ++i)
        if (!signed_conjugation(sites[i], ends[i], true) &&
            !signed_conjugation(sites[i], ends[i], false))
            return false;
    return true;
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

// Dense traces may replace individual expensive supports. Keep their
// normalized Z (including all subsets) until proper raw subsets are known.
Rows dense_trace(const Problem &p, const Support &g, Stats &st) {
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
        // Match the direct solver's cleaned Hermitian transitions in a
        // hybrid run. Keep the independent dense reference unpruned.
        if (!p.r.dense) {
            transitions(p, op, [&](int row, int col, Complex z) {
                int diff = stride[u] * (row % r - col % r);
                if (w >= 0)
                    diff += stride[w] * (row / r - col / r);
                for (int i = 0; i < d; ++i)
                    if (i / stride[u] % r == col % r &&
                        (w < 0 || i / stride[w] % dim[w] == col / r)) {
                        v(i + diff, i) += z;
                        if (diff)
                            v(i, i + diff) += std::conj(z);
                    }
                return true;
            });
        } else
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
            out[i].noalias() = h.diagonal().asDiagonal() * u[i];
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
    if (p.r.dense)
        logarithm(result);
    return result;
}
// Compare the estimated work of closed transition words to polynomial
// matrix products. The mean branching is measured on assembled bonds,
// so e.g. a mostly diagonal interaction does not look dense by dimension.
// The estimate only chooses an algorithm, never a selection rule.
bool prefer_dense(const Problem &p, const Support &g, const Stats &st) {
    const int n = p.r.order, m = g.edges.size();
    if (m >= n || p.r.dense_supports == Mode::Off)
        return false;
    if (p.r.dense_supports == Mode::Force)
        return true;
    if (p.r.two_cuts == Mode::Force || n < 4 || n < 2 * m)
        return false;
    const auto d = st.dimension;
    const auto unit = sizeof(Complex) * (4 * (n + 1) * (p.r.source ? 3 : 1) + 8);
    if (d > std::size_t(INT_MAX) || d > p.budget / unit / d)
        return false;
    Real branching = 0, small = std::numeric_limits<Real>::infinity(), large = 0;
    for (auto [u, v, i] : g.edges) {
        auto &op = p.model.terms[i];
        Real dim = p.energy[g.basis[u]].size() * (v < 0 ? 1 : p.energy[g.basis[v]].size());
        Real nnz = 0, norm = 0;
        unsigned changes = 0;
        int stride = op.left_dimension();
        transitions(p, op, [&](int a, int b, Complex x) {
            nnz += a == b ? 1 : 2;
            if (!p.r.zeeman_gaps.empty()) {
                int x = a % stride - b % stride, y = a / stride - b / stride;
                if (std::abs(x) <= 1 && std::abs(y) <= 1)
                    changes |= (1u << (4 + x * 3 + y)) | (1u << (4 - x * 3 - y));
            }
            norm = std::max(norm, std::abs(x));
            return true;
        });
        small = std::min(small, norm);
        large = std::max(large, norm);
        branching += p.r.zeeman_gaps.empty() ? nnz / dim : std::popcount(changes);
    }
    if (!small || (m > 1 && small < large / 16))
        return false;
    Real paths = std::pow(branching, n);
    if (p.r.source && !p.conserved)
        paths *= 3 * n * n * g.basis.size() * g.basis.size();
    if (!p.r.zeeman_gaps.empty())
        paths /= std::pow(Real(n), Real(g.basis.size()) / 2);
    else
        paths *= 4;
    Real products =
        Real(d) * d * d * (n + 1) * (20 + 4 * n) * p.r.betas.size() * (p.r.source ? 5 : 1);
    // Keep cheap words on the native trace engine. Setup costs and
    // branch estimates are least reliable for tiny jobs.
    return paths > std::max(1.e7L, products);
}
Rows trace(const Problem &p, const Support &g, Stats &st) {
    if (p.r.dense)
        return dense_trace(p, g, st);
    if (prefer_dense(p, g, st)) {
        auto rows = dense_trace(p, g, st);
        st.dense_supports = 1;
        return rows;
    }
    return p.r.zeeman_gaps.empty() ? paths(p, g, st) : zeeman(p, g, st);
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
              const std::vector<Job> &jobs, const Rows &zero, const Problem &p) {
    const auto &c = job.cluster;
    int n = p.r.order, all = (1 << c.size()) - 1;
    auto nt = p.r.betas.size();
    auto id = [&](Cluster v) { return ids.at(canonicalize(graph, std::move(v)).terms); };
    job.linked = job.raw;
    if (p.r.dense) {
        for (const auto &child : local_children(graph, c)) {
            int index = id(child);
            if (index < 0)
                continue;
            const auto &other = jobs[index].linked;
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
            raw[mask] = index < 0 ? &zero : &jobs[index].raw;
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
    if (job.stats.dense_supports) {
        // The path solver stores only terms using EVERY edge. Strip out
        // every proper nonempty subset, including disconnected products.
        // The empty subset is exactly one, independent of both sources.
        for (int k = 0; k <= n; ++k)
            for (std::size_t t = 0; t < nt; ++t) {
                if (k < int(c.size())) {
                    job.raw[k][t] = job.linked[k][t] = {};
                    continue;
                }
                Sum s;
                s.add(job.raw[k][t]);
                for (int mask = 1; mask < all; ++mask)
                    s.add((*raw[mask])[k][t] * (-1));
                job.raw[k][t] = s.get();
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
        const auto a = p.energy.size();
        const auto &site = model.model.sites[a];
        bool tilted = !site.h0.isDiagonal(0);
        if (!r.zeeman_gaps.empty()) {
            auto h = site.spins[0].spin_field(site.reference->field, site.reference->mu_b);
            tilted = h.x() != 0 || h.y() != 0;
        }
        p.clean_rotation.push_back(cleanup && tilted);
        auto &levels = p.energy.emplace_back();
        for (auto e : f.energies)
            levels.push_back(r.zeeman_gaps.empty() ? e.real() - f.energies[0].real()
                                                   : r.zeeman_gaps[a] * levels.size());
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
                p.q[a] += f.c * (r.zeeman_gaps.empty()
                                     ? model.rotate(a, f.left.dense())
                                     : zeeman_probe(model.model.sites[a], f.left.dense()));
            }
        }
        for (auto &q : p.q) {
            if (!q.allFinite() || (q - q.adjoint()).norm() > 1e-13L * q.norm())
                throw std::invalid_argument("expected a Hermitian probe");
            q = ((q + q.adjoint()) * Real(.5)).eval();
            out.infinite_mean += q.trace().real() / q.rows();
            auto a = p.charge_error.size();
            Real floor =
                p.clean_rotation[a] && !sources[a].separated() ? rotation_error(q.norm()) : 0;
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
    const bool prune = !r.dense && r.limits.selection_rules;
    const bool unitary = prune && odd_bridge_factors(model);
    // Source derivatives can leave an odd insertion on each detached side.
    out.antiunitary =
        prune && !unitary && !r.source && r.time_reversal && antiunitary_bridges(model);
    out.bridges = p.bridges = unitary || out.antiunitary;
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
    // A proved-zero graph still participates in placement and subgraph
    // lookup. Represent it by -1 and use a common zero for its raw trace.
    // The linked trace is also zero through n by the same bridge bound.
    Rows zero;
    const std::size_t grid = (n + 1) * (sizeof(Grid) + nt * sizeof(Jet));
    std::size_t used = 0;
    auto charge = [&](std::size_t amount) {
        if (amount > cap - used)
            throw std::length_error(
                "strong coupling catalogue exceeds max_support_workspace_bytes");
        used += amount;
    };
    charge((n + 1) * nt * sizeof(Jet) * 3);
    for (auto &c : clusters) {
        auto sites = cluster_sites(graph, c);
        if (jobs.size() >= std::size_t(std::numeric_limits<int>::max()))
            throw std::length_error("strong coupling job index exceeds addressable range");
        int index = jobs.size();
        auto key = keys.end();
        if (limits.high_field_graphs) {
            key = keys.try_emplace(colors(c, sites).key, index).first;
            index = key->second;
        }
        auto &s = out.stats[c.size()];
        if (index == int(jobs.size())) {
            ++s.graphs;
            if (limits.high_field_graphs)
                charge(128 + key->first.capacity() * sizeof(int));
            if (p.bridges && bridge_minimum(graph, c, bool(r.source)) > std::size_t(n)) {
                if (zero.empty()) {
                    charge(grid);
                    zero.assign(n + 1, Grid(nt));
                }
                ++s.skipped;
                index = -1;
                if (limits.high_field_graphs)
                    key->second = index;
            } else {
                charge(sizeof(Job) + 2 * grid + 1024);
                s.coefficient_bytes += 2 * (n + 1) * nt * sizeof(Jet);
                Job job;
                job.support = make_graph(model, c, sites);
                job.cluster = c;
                jobs.push_back(std::move(job));
            }
        }
        charge(160 + 2 * c.size() * sizeof(Instance));
        ids.emplace(c, index);
        if (index >= 0)
            ++jobs[index].multiplicity;
        ++s.placements;
    }
    // Release enumeration storage before allocating the coefficient grids.
    decltype(clusters){}.swap(clusters);
    keys.clear();
    if (!jobs.empty() && !r.dense &&
        grid * ((std::size_t(1) << jobs.back().cluster.size()) + 1) > cap - used)
        throw std::length_error("strong subtraction exceeds max_support_workspace_bytes");
    out.workers = std::max(1, std::min(int(jobs.size()), limits.threads));
    p.budget = limits.max_dense_workspace_bytes / out.workers;
    if (r.dense) {
        std::size_t largest = 0;
        for (auto &j : jobs) {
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
    // A translated copy uses the same frame, transition stream and cleanup
    // threshold. Share certified repairs within this request only. Allow
    // for both single and double crossings and sparse plus dense storage.
    // Release them before subtraction, which can use the same space.
    if (r.compact_corrections && !r.dense && r.zeeman_gaps.empty() && jobs.size() > 1) {
        std::size_t space = cap - used;
        bool fits = true;
        for (const auto &term : model.terms) {
            std::size_t entries = 0;
            for (auto site : term.sites) {
                std::size_t d = p.energy[site.basis].size();
                entries += d * d;
            }
            const auto need = 2 * (sizeof(Repair) +
                                   max_repaired_channels * (1024 + 2 * entries * sizeof(Complex)));
            if (need > space) {
                fits = false;
                break;
            }
            space -= need;
        }
        if (fits)
            p.repairs = std::make_unique<Repair[]>(2 * model.terms.size());
    }
    auto prepared = Clock::now();
    out.preparation = std::chrono::duration<double>(prepared - start).count();
    // Report the same (support size, placement count) as enumeration,
    // but only once that size has actually been traced. Call back on the
    // caller's thread, after any serial retries. Without a callback let
    // workers take jobs across all sizes in a single dynamic schedule.
    std::vector<std::exception_ptr> failures(jobs.size());
    const auto share = p.budget;
    int first = 0;
    for (int size = progress ? 1 : n; size <= n && size > 0; ++size) {
        int last = first;
        while (last < int(jobs.size()) && int(jobs[last].cluster.size()) <= size)
            ++last;
        p.budget = share;
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(out.workers)
#endif
        for (int i = first; i < last; ++i) {
            auto &j = jobs[i];
            try {
                check_dimension(p, j.support, j.stats);
                j.raw = trace(p, j.support, j.stats);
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
                    auto &j = jobs[i];
                    p.budget = limits.max_dense_workspace_bytes;
                    try {
                        j.stats = {};
                        j.stats.retries = 1;
                        check_dimension(p, j.support, j.stats);
                        j.raw = trace(p, j.support, j.stats);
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
                                             ", support " + std::to_string(i) + " (" +
                                             std::to_string(jobs[i].cluster.size()) +
                                             " weak links): " + e.what());
                }
            }
        if (progress && out.stats[size].placements)
            progress(size, out.stats[size].placements);
        first = last;
    }
    p.repairs.reset();
    auto traced = Clock::now();
    out.traces = std::chrono::duration<double>(traced - prepared).count();
    std::vector<std::vector<Sum>> total(n + 1, std::vector<Sum>(nt));
    for (auto &job : jobs) {
        subtract(job, graph, ids, jobs, zero, p);
        auto &dst = out.stats[job.cluster.size()];
        auto &s = job.stats;
        dst.splits += s.splits;
        dst.factored += s.factored;
        dst.bridge_retries += s.bridge_retries;
        dst.double_cuts += s.double_cuts;
        dst.loop_cuts += s.loop_cuts;
        dst.cut_hits += s.cut_hits;
        dst.arc_pairs += s.arc_pairs;
        dst.cut_skips += s.cut_skips;
        dst.cut_work_skips += s.cut_work_skips;
        dst.cut_channel_skips += s.cut_channel_skips;
        dst.cut_memory_skips += s.cut_memory_skips;
        dst.max_cut_channels = std::max(dst.max_cut_channels, s.max_cut_channels);
        dst.max_input_factors = std::max(dst.max_input_factors, s.max_input_factors);
        dst.compact_links += s.compact_links;
        dst.certified_links += s.certified_links;
        dst.matrix_unit_links += s.matrix_unit_links;
        dst.factor_mismatches += s.factor_mismatches;
        dst.corrected_links += s.corrected_links;
        dst.max_corrected_channels = std::max(dst.max_corrected_channels, s.max_corrected_channels);
        dst.dense_supports += s.dense_supports;
        dst.words += s.words;
        dst.paths += s.paths;
        dst.tables += s.tables;
        dst.spin_traces += s.spin_traces;
        dst.ladder_paths += s.ladder_paths;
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
    if (r.two_cuts == Mode::Force &&
        std::none_of(out.stats.begin(), out.stats.end(),
                     [](const Stats &s) { return s.double_cuts || s.loop_cuts; }))
        throw std::invalid_argument("thermal_two_cuts forced but no eligible two-crossing term");
    if (r.dense_supports == Mode::Force &&
        std::none_of(out.stats.begin(), out.stats.end(),
                     [](const Stats &s) { return s.dense_supports; }))
        throw std::invalid_argument("thermal_dense_supports forced but no repeated support");
    out.subtraction = std::chrono::duration<double>(Clock::now() - traced).count();
    return out;
}
} // namespace glc::strong
