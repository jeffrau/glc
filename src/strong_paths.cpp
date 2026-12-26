#include "strong_coupling.hpp"
#include "strong_intervals.hpp"
#include <bit>
#include <numeric>
#include <unordered_map>

namespace glc::strong {
namespace {
// A link event has an incoming and outgoing local level at each end.
// Sum the physical links BEFORE building these lists, retaining interference.
struct Move {
    int levels[4];
    Complex value;
};
struct Moves {
    std::vector<Move> entries;
    int dims[4] = {1, 1, 1, 1};
    struct Index {
        std::vector<std::vector<int>> groups;
    };
    std::array<Index, 16> index;
    void prepare(int mask, std::size_t &bytes, std::size_t budget) {
        auto &v = index[mask].groups;
        if (!v.empty())
            return;
        std::size_t count = 1;
        for (int i = 0; i < 4; ++i)
            if (mask & (1 << i)) {
                if (count > budget / sizeof(std::vector<int>) / dims[i])
                    throw std::length_error("transition index exceeds max_local_workspace_bytes");
                count *= dims[i];
            }
        bytes += count * sizeof(std::vector<int>) + entries.size() * 32;
        if (bytes > budget)
            throw std::length_error("transition index exceeds max_local_workspace_bytes");
        v.resize(count);
        for (int i = 0; i < int(entries.size()); ++i) {
            int key = 0;
            for (int j = 0; j < 4; ++j)
                if (mask & (1 << j))
                    key = key * dims[j] + entries[i].levels[j];
            v[key].push_back(i);
        }
    }
};
struct Event {
    int u, v, id, count;
};
using Events = std::vector<Event>;
struct Mark {
    int site = -1, id = -1;
}; // -1 means the sum of the local Q's.
struct Amplitude {
    Complex z{}, err{};
    Real q = 0, q2 = 0, eq = 0, eq2 = 0, scale = 0;
    void add(Complex x, Real charge) {
        detail::add_compensated(z, err, x);
        scale += std::abs(x.real()) + std::abs(x.imag());
        if (charge != 0) {
            detail::add_compensated(q, eq, x.real() * charge);
            detail::add_compensated(q2, eq2, x.real() * charge * charge);
        }
    }
};
// Orbit all imaginary-time intervals on a vertex between consecutive
// incident events. Joining two events fixes the shared level exactly.
// The traversal order for assigning indices is independent of time order.
struct Step {
    Moves *moves;
    int width, mask = 0;
    int slot[4]{}, dim[4]{};
    int match[4]{}, nm = 0;
    bool loop[2]{};
    unsigned long long times[2]{};
    const Matrix *q[2]{};
};
using Nodes = std::array<Real, 12>;
struct Table {
    std::map<Nodes, Amplitude> general;
    std::unordered_map<std::uint64_t, Amplitude> binary;
    int length = 0;
    bool charge = false;
    std::size_t size() const {
        return general.size() + binary.size();
    }
};

struct Paths {
    const Problem &p;
    const Support &g;
    Stats &stats;
    int nt;
    std::size_t bytes = 0;
    std::vector<Moves> ops;
    std::vector<int> sources;
    std::vector<std::vector<std::pair<int, int>>> ends;
    Real gap = 0;
    bool binary = true;
    std::vector<int> basis;
    std::vector<Grid> inverse;
    int slot[25]{}, origin[25]{};
    std::array<Step, 12> steps;
    int labels[24]{};

    unsigned short time_bits[24]{};
    int intervals;
    int vertex_order[24]{};
    bool real = true;
    std::size_t byte_limit;
    Table *table = nullptr;

    void reserve(std::size_t n) {
        if (n > byte_limit - bytes)
            throw std::length_error("strong path table exceeds max_local_workspace_bytes");
        bytes += n;
        stats.memory = std::max(stats.memory, bytes);
    }
    int onsite(const Matrix &m, Real floor = 0) {
        reserve(sizeof(Moves) * 2);
        int d = m.rows();
        Moves op;
        op.dims[0] = op.dims[1] = d;
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                if (m(j, i) != Complex{} && (!floor || std::abs(m(j, i)) > floor)) {
                    reserve(2 * sizeof(Move));
                    op.entries.push_back({{i, j, 0, 0}, -m(j, i)});
                }
        ops.push_back(std::move(op));
        return ops.size() - 1;
    }
    Paths(const Problem &pr, const Support &graph, Stats &s)
        : p(pr), g(graph), stats(s), nt(pr.r.betas.size()), byte_limit(p.budget) {
        reserve((p.r.order + 1) * nt * sizeof(Jet) * 6 + 32768);
        basis = g.basis;
        for (int a : basis) {
            for (Real x : p.energy[a])
                if (x != 0) {
                    if (!gap)
                        gap = x;
                    else if (x != gap)
                        binary = false;
                }
            auto &z = inverse.emplace_back();
            for (auto x : p.sites[a])
                z.push_back(x.inverse());
        }
        for (auto [u, v, id] : g.edges) {
            const auto &op = p.model.terms[id];
            int d = op.left_dimension(), b = v < 0 ? 1 : int(p.energy[basis[v]].size());
            reserve(sizeof(Moves) * 2);
            Moves moves;
            moves.dims[0] = moves.dims[1] = d;
            moves.dims[2] = moves.dims[3] = b;
            transitions(p, op, [&](int j, int i, Complex value) {
                reserve(sizeof(Move) * 2);
                moves.entries.push_back({{i % d, j % d, i / d, j / d}, value});
                if (i != j) {
                    reserve(sizeof(Move) * 2);
                    moves.entries.push_back({{j % d, i % d, j / d, i / d}, std::conj(value)});
                }
                return true;
            });
            ops.push_back(std::move(moves));
        }
        if (p.r.source) {
            for (int a : basis)
                sources.push_back(onsite(p.q[a]));
            if (p.bridges && p.r.limits.thermal_bridge_responses)
                for (auto [u, v, id] : g.edges) {
                    auto &end = ends.emplace_back();
                    auto mark = [&](int site, const Matrix &m) {
                        return onsite(m, p.clean_rotation[basis[site]] ? rotation_error(m.norm()) : 0);
                    };
                    for (auto &f : p.model.terms[id].factors)
                        end.emplace_back(mark(u, f.left.dense()), mark(v, f.right.dense()));
                }
        }
        for (auto [u, v, id] : g.edges)
            if (!ends.empty())
                for (auto &f : p.model.terms[id].factors) {
                    auto a = f.left.dense(), b = f.right.dense();
                    if (f.c.imag() != 0 || a != a.adjoint() || b != b.adjoint())
                        ends.clear();
                }
        for (const auto &op : ops)
            for (auto &x : op.entries)
                if (x.value.imag() != 0)
                    real = false;
    }
    void check_table() {
        stats.high_water = std::max(stats.high_water, table->size());
        auto need = table->size() * (sizeof(Nodes) + sizeof(Amplitude) + 128);
        if (need > byte_limit - bytes)
            throw std::length_error("energy histogram exceeds max_local_workspace_bytes");
        stats.memory = std::max(stats.memory, bytes + need);
    }
    template <bool Binary, bool Charge, class X>
    void walk(int pos, X amplitude, std::uint64_t packed, Real charge) {
        if (pos == table->length) {
            ++stats.paths;
            if constexpr (Binary) {
                std::uint64_t key = 0;
                for (int i = 0; i < table->length; ++i, packed >>= 4)
                    key += std::uint64_t(1) << ((packed & 15) * 4);
                auto [it, newkey] = table->binary.try_emplace(key);
                if (newkey)
                    check_table();
                it->second.add(amplitude, charge);
            } else {
                Nodes node{};
                // Sum in vertex order, so reversing a path gives the
                // same floating-point key for the conjugate trace.
                for (int i = 0; i < intervals; ++i) {
                    int k = vertex_order[i];
                    Real e = p.energy[labels[k]][slot[k]];
                    for (unsigned b = time_bits[k]; b; b &= b - 1)
                        node[std::countr_zero(b)] += e;
                }
                std::sort(node.begin(), node.begin() + table->length);
                auto [it, newkey] = table->general.try_emplace(node);
                if (newkey)
                    check_table();
                it->second.add(amplitude, charge);
            }
            return;
        }
        auto &step = steps[pos];
        int key = 0;
        for (int i = 0; i < step.nm; ++i)
            key = key * step.dim[i] + slot[step.match[i]];
        for (int i : step.moves->index[step.mask].groups[key]) {
            const Move &move = step.moves->entries[i];
            auto *l = move.levels;
            if ((step.loop[0] && l[0] != l[1]) || (step.loop[1] && l[2] != l[3]))
                continue;
            auto seq = packed;
            auto M = charge;
            for (int j = 0; j < step.width; ++j)
                slot[step.slot[j]] = l[j];
            for (int j = 0; j < step.width / 2; ++j) {
                int level = l[2 * j];
                if constexpr (Binary)
                    if (level && p.energy[labels[step.slot[2 * j]]][level] != 0)
                        seq += step.times[j];
                if constexpr (Charge)
                    if (step.q[j])
                        M += (*step.q[j])(level, level).real();
            }
            if constexpr (std::is_same_v<X, Real>)
                walk<Binary, Charge>(pos + 1, amplitude * move.value.real(), seq, M);
            else
                walk<Binary, Charge>(pos + 1, amplitude * move.value, seq, M);
        }
    }

    void word(const Events &op, const std::vector<int> &w, Real factor) {
        ++stats.words;
        const int m = w.size();
        int last[16];
        std::fill_n(last, 16, -1);
        intervals = 0;
        Step order[12]{};
        for (int i = 0; i < m; ++i) {
            const auto &a = op[w[i]];
            Step &s = order[i];
            s.moves = &ops[a.id];
            s.width = a.v < 0 ? 2 : 4;
            for (int j = 0; j < s.width / 2; ++j) {
                int site = j ? a.v : a.u;
                s.slot[2 * j] = intervals;
                labels[intervals] = basis[site];
                origin[intervals] = i;
                if (last[site] < 0) {
                    if (table->charge)
                        s.q[j] = &p.q[basis[site]];
                }
                last[site] = intervals++;
            }
        }
        for (int i = 0; i < m; ++i) {
            auto &a = op[w[i]];
            auto &s = order[i];
            for (int j = 0; j < s.width / 2; ++j) {
                int site = j ? a.v : a.u;
                int now = s.slot[2 * j], prev = last[site];
                int k = origin[prev];
                order[k].slot[op[w[k]].u == site ? 1 : 3] = now;
                s.loop[j] = prev == now;
                std::uint64_t seq = 0;
                unsigned bits = 0;
                do {
                    k = (k + 1) % m;
                    seq |= std::uint64_t(1) << (4 * k);
                    bits |= 1u << k;
                } while (k != i);
                s.times[j] = seq;
                time_bits[now] = bits;
                last[site] = now;
            }
        }
        if (!binary) {
            int a = 0;
            for (int v = 0; v < int(basis.size()); ++v)
                for (int i = 0; i < m; ++i) {
                    auto &x = op[w[i]];
                    if (x.u == v)
                        vertex_order[a++] = order[i].slot[0];
                    if (x.v == v)
                        vertex_order[a++] = order[i].slot[2];
                }
        }
        unsigned known = 0, used = 0;
        for (int i = 0; i < m; ++i) {
            int best = -1, score = -1;
            for (int j = 0; j < m; ++j)
                if (!(used & (1u << j))) {
                    int points = 4 - order[j].width;
                    for (int k = 0; k < order[j].width; ++k)
                        points += (known >> order[j].slot[k]) & 1;
                    if (points > score) {
                        best = j;
                        score = points;
                    }
                }
            used |= 1u << best;
            auto &s = steps[i] = order[best];
            unsigned seen = known;
            for (int k = 0; k < s.width; ++k) {
                int ix = s.slot[k];
                if (seen & (1u << ix)) {
                    s.mask |= 1 << k;
                    s.dim[s.nm] = s.moves->dims[k];
                    s.match[s.nm++] = ix;
                }
                known |= 1u << ix;
            }
            s.moves->prepare(s.mask, bytes, byte_limit);
        }
        check_table();
        auto run = [&]<bool B, bool Q>() {
            if (real)
                walk<B, Q>(0, factor, 0, 0);
            else
                walk<B, Q>(0, Complex(factor), 0, 0);
        };
        if (binary) {
            if (table->charge)
                run.template operator()<true, true>();
            else
                run.template operator()<true, false>();
        } else {
            if (table->charge)
                run.template operator()<false, true>();
            else
                run.template operator()<false, false>();
        }
    }

    // Fix a distinguished factor at time zero. For multiplicity k its
    // derivative gives k copies. The rest are distinct multiset words.
    void accumulate(Table &dest, Events events, Real scale = 1) {
        table = &dest;
        if (std::any_of(events.begin(), events.end(),
                        [&](auto e) { return ops[e.id].entries.empty(); }))
            return;
        std::vector<int> w;
        int anchor = 0;
        for (int i = 0; i < int(events.size()); ++i) {
            if (events[i].count > events[anchor].count)
                anchor = i;
            w.insert(w.end(), events[i].count, i);
        }
        dest.length = w.size();
        if (w.empty() || w.size() > 12)
            throw std::logic_error("strong word length");
        auto a = std::find(w.begin(), w.end(), anchor);
        std::rotate(w.begin(), a, a + 1);
        do {
            word(events, w, scale / events[anchor].count);
        } while (std::next_permutation(w.begin() + 1, w.end()));
    }
    Grid evaluate(const Table &t) {
        std::vector<Sum> values(nt);
        stats.tables += t.size();
        auto add = [&](const Amplitude &amp, std::vector<Real> energies) {
            auto x = amp.z + amp.err;
            if (std::abs(x.imag()) > 1e-11L * amp.scale)
                throw std::runtime_error("nonreal closed trace in strong coupling");
            Intervals f(std::move(energies));
            for (int j = 0; j < nt; ++j) {
                Real beta = p.r.betas[j];
                Jet w = f.weight(beta);
                Jet a = w * x.real();
                if (t.charge) {
                    a.s = w.v * beta * (amp.q + amp.eq);
                    a.ss = w.v * beta * beta * (amp.q2 + amp.eq2);
                }
                values[j].add(a);
            }
        };
        for (auto &[key, amp] : t.general)
            add(amp, {key.begin(), key.begin() + t.length});
        for (auto &[key, amp] : t.binary) {
            std::vector<Real> e;
            int k = 0;
            for (auto u = key; u; u >>= 4)
                e.insert(e.end(), u & 15, gap * (k++));
            add(amp, std::move(e));
        }
        Grid v;
        for (auto &sum : values)
            v.push_back(sum.get());
        return v;
    }

    // Removing a once-used bridge leaves one insertion in each
    // independent Gibbs trace. Both vanish unless each is differentiated.
    static std::pair<int, unsigned> bridge(const Events &e) {
        for (int i = 0; i < int(e.size()); ++i)
            if (e[i].count == 1) {
                unsigned left = 1u << e[i].u, before;
                do {
                    before = left;
                    for (auto &x : e)
                        if (x.id != e[i].id) {
                            unsigned edge = (1u << x.u) | (1u << x.v);
                            if (left & edge)
                                left |= edge;
                        }
                } while (before != left);
                if (!(left & (1u << e[i].v)))
                    return {i, left};
            }
        return {-1, 0};
    }
    using Values = std::vector<Real>;
    std::map<std::vector<int>, Values> cache;
    Values mixed(unsigned sites, const Events &e, Mark a, Mark b) {
        Values v(nt);
        if ((a.site >= 0 && !(sites & (1u << a.site))) ||
            (b.site >= 0 && !(sites & (1u << b.site))))
            return v;
        if (a.id > b.id)
            std::swap(a, b);
        if (p.conserved && a.site < 0 && b.site >= 0) {
            auto &q = p.q[basis[b.site]];
            auto &op = ops[b.id].entries;
            if (std::none_of(op.begin(), op.end(), [&](const auto &m) {
                    int i = m.levels[0], j = m.levels[1];
                    return std::abs(q(i, i) - q(j, j)) <= p.charge_error[basis[b.site]];
                }))
                return v;
        }
        std::vector<int> key{int(sites), a.id, b.id};
        for (auto &x : e)
            key.push_back(x.id * 16 + x.count);
        if (auto it = cache.find(key); it != cache.end()) {
            ++stats.hits;
            return it->second;
        }

        auto [i, left] = ends.empty() ? std::pair{-1, 0u} : bridge(e);
        if (i >= 0) {
            ++stats.splits;
            unsigned right = sites ^ left;
            Events l, r;
            auto &cut = e[i];
            for (auto x : e)
                if (x.id != cut.id)
                    ((1u << x.u) & left ? l : r).push_back(x);
            auto &factors = p.model.terms[g.edges[cut.id].term].factors;
            std::vector<Real> correction(nt);
            for (int k = 0; k < int(factors.size()); ++k) {
                auto [u, w] = ends[cut.id][k];
                // A static derivative places one mark on either side.
                // The two independent time origins count beta twice.
                auto product = [&](Mark x, Mark y, Real coeff) {
                    auto vl = mixed(left, l, x, {cut.u, u});
                    if (std::all_of(vl.begin(), vl.end(), [](Real z) { return !z; }))
                        return;
                    auto vr = mixed(right, r, y, {cut.v, w});
                    for (int t = 0; t < nt; ++t)
                        if (Real beta = p.r.betas[t])
                            detail::add_compensated(v[t], correction[t],
                                                    -coeff * vl[t] * vr[t] / beta);
                };
                Real c = factors[k].c.real();
                if (a.id == b.id)
                    product(a, b, 2 * c);
                else {
                    product(a, b, c);
                    product(b, a, c);
                }
            }
            for (int t = 0; t < nt; ++t)
                v[t] += correction[t];
        } else {
            Table tab;
            auto each = [&](Mark m, auto emit) {
                if (m.site >= 0)
                    emit(m);
                else
                    for (unsigned k = sites; k; k &= k - 1) {
                        int j = std::countr_zero(k);
                        emit(Mark{j, sources[j]});
                    }
            };
            // With only one other mark, cyclicity moves a conserved
            // charge to any one of the trace intervals.
            tab.charge = p.conserved && a.site < 0;
            each(b, [&](Mark y) {
                Events z = e;
                z.push_back({y.site, -1, y.id, 1});
                if (tab.charge)
                    accumulate(tab, z);
                else
                    each(a, [&](Mark x) {
                        z.push_back({x.site, -1, x.id, 1});
                        accumulate(tab, z);
                        z.pop_back();
                    });
            });
            auto x = evaluate(tab);
            for (int t = 0; t < nt; ++t)
                v[t] = tab.charge ? x[t].s : x[t].v;
        }
        reserve(sizeof(Real) * nt + 192 + sizeof(int) * key.size());
        cache.emplace(std::move(key), v);
        return v;
    }

    std::vector<Grid> run() {
        int n = p.r.order;
        std::vector<std::vector<Sum>> sums(n + 1, std::vector<Sum>(nt));
        unsigned sites = (1u << basis.size()) - 1;
        Events e;
        for (auto [u, v, id] : g.edges)
            e.push_back({u, v, int(e.size()), 1});
        auto monomial = [&](int degree) {
            bool cut = p.bridges && bridge(e).first >= 0;
            if (cut && sources.empty())
                return;
            Grid z(nt);
            if (!cut || ends.empty()) {
                Table t;
                t.charge = p.conserved;
                accumulate(t, e);
                z = evaluate(t);
            }
            if (!sources.empty() && (!p.conserved || (cut && !ends.empty()))) {
                if (!cut) {
                    Table t;
                    for (int i = 0; i < int(basis.size()); ++i) {
                        auto x = e;
                        x.push_back({i, -1, sources[i], 1});
                        accumulate(t, x);
                    }
                    auto one = evaluate(t);
                    for (int j = 0; j < nt; ++j)
                        z[j].s = one[j].v;
                }
                auto two = mixed(sites, e, {}, {});
                for (int j = 0; j < nt; ++j)
                    z[j].ss = two[j];
            }
            for (int j = 0; j < nt; ++j) {
                for (auto &inv : inverse)
                    z[j] = z[j] * inv[j];
                sums[degree][j].add(z[j]);
            }
        };
        auto assign = [&](auto &self, int k, int used) -> void {
            if (k == int(e.size())) {
                monomial(used);
                return;
            }
            for (int i = 1; used + i + int(e.size()) - k - 1 <= n; ++i) {
                e[k].count = i;
                self(self, k + 1, used + i);
            }
        };
        assign(assign, 0, 0);
        std::vector<Grid> v(n + 1, Grid(nt));
        for (int i = 0; i <= n; ++i)
            for (int j = 0; j < nt; ++j)
                v[i][j] = sums[i][j].get();
        return v;
    }
};
} // namespace

std::vector<Grid> paths(const Problem &p, const Support &g, Stats &s) {
    return Paths(p, g, s).run();
}
} // namespace glc::strong
