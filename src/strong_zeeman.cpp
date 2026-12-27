#include "local_symmetry.hpp"
#include "strong_bridges.hpp"
#include "strong_intervals.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <unordered_map>

namespace glc::strong {
// Use the input field itself as the certificate. Testing numerical eigenvalue
// spacings could turn a weak crystal-field splitting into a false degeneracy.
// Rotate all three named spin components before compiling bonds and probes.
bool zeeman_sites(const OperatorModel &model) {
    for (const auto &s : model.sites)
        if (s.spins.size() != 1 || !s.reference || !s.reference->bonds.empty() ||
            !s.reference->weak_bonds.empty() || !s.v.isZero(0) ||
            (s.spins.front().onsite.size() && !s.spins.front().onsite.isZero(0)))
            return false;
    return true;
}
Matrix zeeman_probe(const LocalSystem &s, const Matrix &q) {
    // The physical source is a linear combination of Sx, Sy and Sz.
    // Read its coefficients before transforming to the local field frame.
    int t = s.dimension() - 1;
    Vec3 d(2 * q(0, 1).real() / std::sqrt(Real(t)), -2 * q(0, 1).imag() / std::sqrt(Real(t)),
           2 * q(0, 0).real() / t);
    Matrix result = Matrix::Zero(t + 1, t + 1);
    for (int j = 0; j < 3; ++j)
        result += d[j] * s.operators.at(LocalSystem::spin_name(0, j));
    return result;
}
std::vector<Real> zeeman_reference(OperatorModel &model) {
    std::vector<Real> gaps;
    for (auto &s : model.sites) {
        if (!local_detail::reference_matches(s))
            throw std::invalid_argument("inconsistent Zeeman reference");
        auto &a = s.spins.front();
        Vec3 h = a.spin_field(s.reference->field, s.reference->mu_b);
        Real gap = h.stableNorm();
        if (!std::isfinite(gap))
            throw std::invalid_argument("nonfinite Zeeman splitting");
        gaps.push_back(gap);
        Tensor axes = Tensor::Identity();
        if (gap && (h.x() || h.y() || h.z() < 0)) {
            axes.col(2) = h / gap;
            axes.col(0) = axes.col(2).unitOrthogonal();
            axes.col(1) = axes.col(2).cross(axes.col(0));
        }
        auto spin = spin_matrices(a.twice_spin);
        s.h0 = -gap * spin[2];
        for (int i = 0; i < 3; ++i) {
            auto &op = s.operators.at(LocalSystem::spin_name(0, i));
            op.setZero();
            for (int j = 0; j < 3; ++j)
                op += axes(i, j) * spin[j];
        }
    }
    return gaps;
}

namespace {
// At most ten exchange events and two source insertions. A local closed
// walk has at most six steps in either direction. The sum of the local
// ranges is at most the number of bond events plus half the source count.
// Four bits per time interval thus suffice, regardless of the spin.
constexpr int max_events = 12;
using Packed = std::uint64_t;
using Nodes = std::array<Real, max_events>;
struct Walk {
    Packed profile = 0; // local rung above the lowest visited index, before each visit
    std::array<int, max_events> change{};
    int trace;
};
struct Vertex {
    int degree = 0;
    Packed times[max_events]{}; // map local visits onto the global time circle
    std::vector<Walk> *walks = nullptr;
};
struct Link {
    int neighbor, here, there;
    const Complex *weight;
    bool reverse;
};
struct Operator {
    int u, v;
    Complex weight[9]{};
};

// The parser admits only linear spin operators at either end. One
// nonvanishing element of each ladder fixes its coefficient for every m.
// Read the assembled interaction so different Cartesian terms can cancel.
struct Element {
    int in, out;
    Real value;
};
Element sample(int twice, int change) {
    if (change == 0)
        return {0, 0, Real(twice) / 2};
    return {change < 0, change > 0, std::sqrt(Real(twice))};
}

// A product is specified exactly by a list of local trace indices and
// the interval grid index. Grouping it before running over temperatures
// also sums interfering amplitudes before multiplying Boltzmann factors.
using Product = std::array<int, max_events + 1>;
struct ProductHash {
    std::size_t operator()(const Product &key) const {
        std::size_t h = 0;
        for (int x : key)
            h = h * 1000003 + x;
        return h;
    }
};
struct Amplitude {
    Real value = 0, error = 0, imag = 0, imag_error = 0;
};

struct Ladder {
    const Problem &p;
    const Support &g;
    Stats &stats;
    int vertices, nt;
    bool uniform = true;
    Real gap;
    std::size_t used = 0;
    std::vector<Operator> ops;
    std::map<std::pair<int, int>, std::vector<Walk>> lists;
    std::vector<Grid> grids;
    std::map<std::pair<int, Packed>, int> traces;
    std::unordered_map<Packed, int> common[2];
    std::map<Nodes, int> unequal[2];
    std::unordered_map<Product, Amplitude, ProductHash> products;
    std::size_t product_capacity = 0;
    Product factors{};
    Vertex vertex[max_events];
    std::vector<Link> links[max_events];
    std::array<int, max_events> order{};
    const Walk *chosen[max_events]{};
    Packed levels[max_events]{};
    std::vector<Sum> sum;
    int length = 0, marks = 0, active = 0;
    bool open = false;
    std::vector<int> sources;
    TwoCuts<Ladder> *cross = nullptr, *arc = nullptr;
    bool try_cut(const Events &e, int degree, int derivatives) const {
        // Sparse and unequal-gap words have little compression.
        Real work = 1;
        for (auto x : e) {
            int changes = 0;
            for (auto z : ops[x.id].weight)
                changes += z != Complex{};
            for (int i = 0; i < x.count; ++i)
                work *= changes;
        }
        if (derivatives && !p.conserved)
            work *= degree * degree * e.size() * e.size();
        return work >= (uniform ? 200000 : 2000000) * nt;
    }

    int add_grid() {
        reserve(128 + nt * sizeof(Jet));
        grids.emplace_back().reserve(nt);
        return int(grids.size()) - 1;
    }
    void reserve(std::size_t n) {
        if (n > p.budget - used)
            throw std::length_error("zeeman trace exceeds max_local_workspace_bytes");
        used += n;
        stats.memory = std::max(stats.memory, used);
    }
    Ladder(const Problem &pr, const Support &graph, Stats &s)
        : p(pr), g(graph), stats(s), vertices(g.basis.size()), nt(pr.r.betas.size()),
          gap(pr.r.zeeman_gaps.at(g.basis[0])) {
        if (vertices > max_events || p.r.order + 2 > max_events)
            throw std::logic_error("Zeeman word exceeds packed capacity");
        reserve(32768 + (p.r.order + 8) * sizeof(Jet) * nt);
        sum.resize(nt);
        for (int a : g.basis)
            if (p.r.zeeman_gaps[a] != gap)
                uniform = false;
        for (auto [u, v, id] : g.edges) {
            if (v < 0)
                throw std::logic_error("unexpected onsite Zeeman perturbation");
            auto &op = ops.emplace_back(Operator{u, v});
            auto &bond = p.model.terms[id];
            int d = bond.left_dimension();
            const Real floor = transition_error(p, bond);
            for (int i = -1; i <= 1; ++i)
                for (int j = -1; j <= 1; ++j) {
                    auto a = sample(d - 1, i), b = sample(twice(v), j);
                    // Read the same Hermitian triangle as the conservation
                    // test. Opposite steps are exact conjugates.
                    int from = a.in + d * b.in, to = a.out + d * b.out;
                    for (auto [row, x] : bond.column(std::min(from, to)))
                        if (row == std::max(from, to) && std::abs(x) > floor) {
                            if (from == to)
                                x = x.real();
                            op.weight[3 * (1 + i) + 1 + j] =
                                (to < from ? std::conj(x) : x) / (a.value * b.value);
                        }
                }
        }
        if (p.r.source && !p.conserved)
            for (int v = 0; v < vertices; ++v) {
                sources.push_back(ops.size());
                auto &op = ops.emplace_back(Operator{v, -1});
                for (int i = -1; i <= 1; ++i) {
                    auto x = sample(twice(v), i);
                    op.weight[i + 1] = -p.q[g.basis[v]](x.out, x.in) / x.value;
                }
            }
    }
    // Single cuts use a Hermitian basis on the smaller fragment.
    // Double cuts can keep complex channels. Each partner combines exchange
    // channels, including antisymmetric and off-axis couplings.
    template <class Emit> void endpoints(int id, bool reverse, Emit emit, bool pair = false) {
        Operator op = ops[id];
        if (reverse) {
            std::swap(op.u, op.v);
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < a; ++b)
                    std::swap(op.weight[3 * a + b], op.weight[3 * b + a]);
        }
        auto add = [&](int v, std::array<Complex, 3> weights) {
            reserve(3 * sizeof(Operator));
            auto &o = ops.emplace_back(Operator{v, -1});
            std::copy(weights.begin(), weights.end(), o.weight);
            return int(ops.size()) - 1;
        };
        for (int axis = 0; axis < 3; ++axis) {
            std::array<Complex, 3> l{}, r{};
            if (pair) {
                // Open two-endpoint traces keep complex amplitudes, so
                // a single ladder change can label each channel.
                l[axis] = 1;
            } else if (axis == 0)
                l[0] = l[2] = Real(.5);
            else if (axis == 1) {
                l[0] = Complex(0, -.5);
                l[2] = Complex(0, .5);
            } else
                l[1] = 1;
            for (int k = 0; k < 3; ++k) {
                auto a = op.weight[k], b = op.weight[k + 6];
                r[k] = pair        ? op.weight[3 * axis + k]
                       : axis == 0 ? a + b
                       : axis == 1 ? Complex(0, 1) * (a - b)
                                   : op.weight[k + 3];
            }
            if (r[0] != Complex{} || r[1] != Complex{} || r[2] != Complex{}) {
                int a = add(op.u, l), b = add(op.v, r);
                if (reverse)
                    std::swap(a, b);
                emit(a, b, Real(1));
            }
        }
    }
    int twice(int v) const {
        return int(p.energy[g.basis[v]].size()) - 1;
    }

    // For a fixed sequence of changes let r(t) have minimum zero.
    // Every allowed spin history is k+r(t) for a single offset k. The
    // exp(-beta*h*k) factors are independent between sites, so the k sums
    // can be performed here once, outside the many-site contraction.
    std::vector<Walk> &local(int v, int degree) {
        int a = g.basis[v], t = twice(v);
        auto [it, fresh] = lists.try_emplace({a, degree});
        auto &list = it->second;
        if (!fresh)
            return list;
        reserve(192);
        Walk w;
        auto next = [&](auto &self, int i, int pos, int low, int high) -> void {
            if (i < degree) {
                for (int delta = -1; delta <= 1; ++delta) {
                    int x = pos + delta, l = std::min(x, low), h = std::max(x, high);
                    if (std::abs(x) > degree - i - 1 || h - l > t)
                        continue;
                    w.change[i] = delta;
                    self(self, i + 1, x, l, h);
                }
                return;
            }
            reserve(3 * sizeof(Walk));
            auto &out = list.emplace_back(w);
            pos = -low;
            // The offset sum only needs counts of diagonal visits and of
            // positive crossings at each relative height. A conserved probe
            // also samples the original level at the marked time.
            Packed key = p.conserved ? pos : 0;
            for (int j = 0; j < degree; ++j) {
                out.profile |= Packed(pos) << (4 * j);
                if (w.change[j] >= 0)
                    key += Packed(1) << (4 * (1 + 2 * pos + w.change[j]));
                pos += w.change[j];
            }
            auto [tr, inserted] = traces.try_emplace({a, key});
            if (!inserted) {
                out.trace = tr->second;
                return;
            }
            out.trace = tr->second = add_grid();
            std::vector<Sum> sums(nt);
            // Each upward crossing is paired with a downward crossing
            // at the same boundary. Multiply their squared matrix element.
            for (int k = 0; k <= t - (high - low); ++k) {
                Real amplitude = 1;
                int level = k - low;
                for (int j = 0; j < degree; ++j) {
                    if (!w.change[j])
                        amplitude *= Real(t) / 2 - level;
                    else if (w.change[j] > 0)
                        amplitude *= (level + 1) * (t - level);
                    level += w.change[j];
                }
                Real e = p.energy[a][k];
                for (int j = 0; j < nt; ++j) {
                    Real b = p.r.betas[j], x = amplitude * std::exp(-b * e);
                    Jet term{x, -e * x, e * e * x};
                    if (p.conserved) {
                        Real q = b * p.q[a](level, level).real();
                        term.s = q * x;
                        term.ss = q * q * x;
                    }
                    sums[j].add(term);
                }
            }
            for (auto &s : sums)
                grids[out.trace].push_back(s.get());
            ++stats.spin_traces;
        };
        next(next, 0, 0, 0, 0);
        return list;
    }

    // A common splitting permits an integer histogram. For unequal
    // splittings sum nonnegative integer multiples in fixed site order.
    // The convolution depends only on the multiset of interval energies.
    Nodes energies() const {
        Nodes nodes{};
        for (int v = 0; v < vertices; ++v) {
            Packed x = levels[v];
            for (int i = 0; i < length; ++i, x >>= 4)
                nodes[i] += p.energy[g.basis[v]][x & 15];
        }
        return nodes;
    }
    int intervals(Packed profile) {
        auto fill = [&](int &id, std::vector<Real> nodes) {
            reserve(384);
            Intervals f(std::move(nodes));
            id = add_grid();
            auto &grid = grids[id];
            for (Real b : p.r.betas)
                grid.push_back(f.weight(b, open));
            ++stats.tables;
            stats.high_water =
                std::max(stats.high_water, common[0].size() + common[1].size() + unequal[0].size() +
                                               unequal[1].size());
            return id;
        };
        if (uniform) {
            Packed key = 0;
            for (int i = 0; i < length; ++i, profile >>= 4)
                key += Packed(1) << (4 * (profile & 15));
            auto [it, fresh] = common[open].try_emplace(key);
            if (!fresh)
                return it->second;
            std::vector<Real> nodes;
            for (int i = 0; key; ++i, key >>= 4)
                nodes.insert(nodes.end(), key & 15, gap * i);
            return fill(it->second, std::move(nodes));
        }
        auto nodes = energies();
        // Negative padding distinguishes lengths even for zero fields.
        std::fill(nodes.begin() + length, nodes.end(), Real(-1));
        std::sort(nodes.begin(), nodes.end());
        auto [it, fresh] = unequal[open].try_emplace(nodes);
        if (!fresh)
            return it->second;
        return fill(it->second, {nodes.end() - length, nodes.end()});
    }

    void flush() {
        for (auto &[key, amp] : products) {
            if (arc) {
                auto &row = arc->row(key[active]);
                Complex c(amp.value + amp.error, amp.imag + amp.imag_error);
                for (int j = 0; j < nt; ++j) {
                    Jet z{1};
                    for (int v = 0; v < active; ++v)
                        z = z * grids[key[v]][j];
                    row.amplitudes[j].add(c, z, row.marks);
                }
                continue;
            }
            const auto &w = grids[key[active]];
            Real a = amp.value + amp.error;
            for (int j = 0; j < nt; ++j) {
                if (marks) {
                    Real x = w[j].v * a;
                    for (int v = 0; v < active; ++v)
                        x *= grids[key[v]][j].v;
                    if (marks == 1)
                        detail::add_compensated(sum[j].value.s, sum[j].error.s, x);
                    else
                        detail::add_compensated(sum[j].value.ss, sum[j].error.ss, x);
                } else {
                    Jet x = w[j] * a;
                    for (int v = 0; v < active; ++v)
                        x = x * grids[key[v]][j];
                    sum[j].add(x);
                }
            }
        }
        products.clear();
    }

    void contract(int index, Complex amplitude, Packed profile) {
        if (index == active) {
            ++stats.ladder_paths;
            if (arc) {
                if (uniform)
                    factors[active] = arc->packed(profile, length);
                else {
                    auto nodes = energies();
                    factors[active] = arc->nodes(nodes.data(), length);
                }
            } else {
                // Reversed full words have conjugate amplitudes.
                if (!amplitude.real())
                    return;
                factors[active] = intervals(profile);
            }
            auto [it, inserted] = products.try_emplace(factors);
            if (inserted && products.size() > product_capacity) {
                reserve(192);
                ++product_capacity;
            }
            detail::add_compensated(it->second.value, it->second.error, amplitude.real());
            if (arc)
                detail::add_compensated(it->second.imag, it->second.imag_error, amplitude.imag());
            if (products.size() >= 32768)
                flush();
            return;
        }
        int v = order[index];
        auto &s = vertex[v];
        for (const auto &path : *s.walks) {
            Complex x = amplitude;
            for (const auto &link : links[v]) {
                int i = path.change[link.here] + 1, j = 0;
                if (link.neighbor >= 0) {
                    j = chosen[link.neighbor]->change[link.there] + 1;
                    if (link.reverse)
                        std::swap(i, j);
                    i = 3 * i + j;
                }
                auto c = link.weight[i];
                if (c == Complex{}) {
                    x = 0;
                    break;
                }
                x *= c;
            }
            if (x == Complex{})
                continue;
            chosen[v] = &path;
            factors[index] = path.trace;
            Packed r = 0;
            for (int i = 0; i < s.degree; ++i)
                r += ((path.profile >> (4 * i)) & 15) * s.times[i];
            levels[v] = r;
            contract(index + 1, x, profile + r);
        }
    }

    void word(const Events &events, const std::vector<int> &w, Real coefficient) {
        ++stats.words;
        int last[max_events];
        std::fill_n(last, vertices, -1);
        for (int v = 0; v < vertices; ++v) {
            vertex[v].degree = 0;
            links[v].clear();
            levels[v] = 0;
        }
        for (int i = 0; i < length; ++i) {
            const auto &op = ops[events[w[i]].id];
            for (int v : {op.u, op.v})
                if (v >= 0) {
                    last[v] = i;
                    ++vertex[v].degree;
                }
        }
        // Bind the most constrained sites first. A link needs just one
        // lookup, when the later of its two local words becomes known.
        active = 0;
        for (int v = 0; v < vertices; ++v)
            if (vertex[v].degree)
                order[active++] = v;
        std::sort(order.begin(), order.begin() + active,
                  [&](int a, int b) { return vertex[a].degree < vertex[b].degree; });
        int rank[max_events];
        for (int i = 0; i < active; ++i) {
            int v = order[i];
            rank[v] = i;
            auto &s = vertex[v];
            s.walks = &local(v, s.degree);
            s.degree = 0;
        }
        auto visit = [&](int v, int i) {
            auto &s = vertex[v];
            Packed mask = 0;
            do {
                last[v] = (last[v] + 1) % length;
                mask |= Packed(1) << (4 * last[v]);
            } while (last[v] != i);
            s.times[s.degree] = mask;
            return s.degree++;
        };
        for (int i = 0; i < length; ++i) {
            const auto &op = ops[events[w[i]].id];
            int a = op.u, b = op.v;
            int j = visit(a, i);
            if (b < 0)
                links[a].push_back({-1, j, 0, op.weight, false});
            else {
                int k = visit(b, i);
                if (rank[a] < rank[b])
                    links[b].push_back({a, k, j, op.weight, true});
                else
                    links[a].push_back({b, j, k, op.weight, false});
            }
        }
        contract(0, coefficient, 0);
    }

    Grid leaf(Events e, unsigned sites, bool marked, int derivatives) {
        open = marked;
        factors = {};
        std::fill(sum.begin(), sum.end(), Sum{});
        std::vector<int> counts;
        for (auto x : e)
            counts.push_back(x.count);
        auto emit = [&]() {
            cyclic_words(counts, [&](const auto &w, int copies) {
                length = w.size();
                word(e, w, (marks == 2 ? Real(2) : Real(1)) / copies);
            });
        };
        marks = 0;
        emit();
        flush();
        // A conserved charge may be evaluated at the marked time. The
        // shared planner guarantees at most one endpoint in that case.
        if (derivatives && !p.conserved) {
            int first = e.size();
            for (int v = 0; v < vertices; ++v)
                if (sites & (1u << v)) {
                    e.push_back({v, -1, int(g.edges.size()) + v, 0});
                    counts.push_back(0);
                }
            for (marks = 1; marks <= derivatives; ++marks) {
                for (int a = first; a < int(e.size()); ++a) {
                    ++counts[a];
                    if (marks == 1)
                        emit();
                    else
                        for (int b = a; b < int(e.size()); ++b) {
                            ++counts[b];
                            emit();
                            --counts[b];
                        }
                    --counts[a];
                }
                flush();
            }
        }
        Grid z(nt);
        for (int t = 0; t < nt; ++t)
            z[t] = sum[t].get();
        return z;
    }

    static constexpr bool constant_arcs = false;

    void arc_word(const Events &op, const std::vector<int> &w, TwoCuts<Ladder> &a) {
        length = w.size();
        arc = &a;
        factors = {};
        word(op, w, 1);
        flush();
        arc = nullptr;
    }
    Grid fragment(const Events &e, unsigned sites, int derivatives) {
        Grid cut;
        if (cross->evaluate(e, sites, derivatives, true, cut))
            return cut;
        return leaf(e, sites, true, derivatives);
    }

    std::vector<Grid> run(bool *attempted) {
        const bool prune = p.bridges && !p.r.source;
        BridgePlan plan(*this, !prune && p.r.limits.thermal_bridge_responses ? attempted : nullptr);
        TwoCuts two(*this, attempted);
        cross = &two;
        std::vector<Grid> result(p.r.order + 1, Grid(nt));
        int bonds = g.edges.size();
        Events e;
        for (auto [u, v, id] : g.edges)
            e.push_back({u, v, int(e.size()), 1});
        std::vector<Sum> total(nt);
        auto assign = [&](auto &self, int i, int remaining) -> void {
            if (i + 1 == bonds) {
                e[i].count = remaining;
                if (prune && bridge(e).first >= 0)
                    return;
                Grid z;
                if (!plan.evaluate(e, z) &&
                    !two.evaluate(e, (1u << vertices) - 1, p.r.source ? 2 : 0, false, z))
                    z = leaf(e, (1u << vertices) - 1, false, p.r.source ? 2 : 0);
                for (int t = 0; t < nt; ++t)
                    total[t].add(z[t]);
                return;
            }
            for (int k = 1; k <= remaining - (bonds - 1 - i); ++k) {
                e[i].count = k;
                self(self, i + 1, remaining - k);
            }
        };
        for (int n = bonds; n <= p.r.order; ++n) {
            std::fill(total.begin(), total.end(), Sum{});
            assign(assign, 0, n);
            for (int j = 0; j < nt; ++j) {
                Jet x = total[j].get();
                for (int v : g.basis)
                    x = x * p.sites[v][j].inverse();
                result[n][j] = x;
            }
        }
        return result;
    }
};
} // namespace

std::vector<Grid> zeeman(const Problem &p, const Support &g, Stats &s) {
    return trace_support<Ladder>(p, g, s);
}
} // namespace glc::strong
