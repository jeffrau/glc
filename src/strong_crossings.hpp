#pragma once
#include "strong_intervals.hpp"
#include <bit>
#include <unordered_map>

namespace glc::strong {
// A time arc is the convolution of exponentials at its visited energies.
// Pointwise multiplication of two such convolutions interleaves the
// transitions. At (i,j) the energy is a_i + b_j. Equal lists at a grid
// point have identical continuations, including for repeated levels.
using Arc = std::vector<Real>;
using Shuffles = std::map<Arc, int>;
inline Shuffles shuffle_arcs(const Arc &a, const Arc &b) {
    if (a.size() == 1 || b.size() == 1) {
        Arc out = a.size() == 1 ? b : a;
        for (auto &x : out)
            x += a.size() == 1 ? a[0] : b[0];
        return {{std::move(out), 1}};
    }
    std::vector<Shuffles> row(b.size());
    row[0][{}] = 1;
    for (Real x : a) {
        for (std::size_t j = 0; j < b.size(); ++j) {
            Shuffles next;
            auto step = [&](const Shuffles &src) {
                for (auto &[key, n] : src) {
                    Arc v(key);
                    v.push_back(x + b[j]);
                    next[std::move(v)] += n;
                }
            };
            step(row[j]);
            if (j)
                step(row[j - 1]);
            row[j].swap(next);
        }
    }
    return std::move(row.back());
}

// Fix the first endpoint, then locate the other one in every possible
// position. A node at i is the interval BEFORE event i. Arc 1 therefore
// has indices [1,second], and the complement includes zero. Source
// insertions are coefficients here. Convert to derivatives at the join.
template <class Emit>
void arc_words(Events events, Event first, Event second, unsigned sites, int derivatives,
               const std::vector<int> &sources, Emit emit) {
    int start = events.size();
    events.push_back(first);
    events.push_back(second);
    std::vector<int> w{start};
    for (int i = 0; i < start; ++i)
        w.insert(w.end(), events[i].count, i);
    w.push_back(start + 1);
    auto visit = [&](int marks) {
        if (w.size() > 12)
            throw std::logic_error("too many events on a thermal arc");
        do {
            int split = int(std::find(w.begin() + 1, w.end(), start + 1) - w.begin());
            emit(events, w, split, marks);
        } while (std::next_permutation(w.begin() + 1, w.end()));
    };
    visit(0);
    if (!derivatives || sources.empty())
        return;
    for (unsigned u = sites; u; u &= u - 1) {
        int i = std::countr_zero(u);
        w.push_back(events.size());
        events.push_back({i, -1, sources[i], 1});
        visit(1);
        if (derivatives == 2)
            for (unsigned v = u; v; v &= v - 1) {
                int j = std::countr_zero(v);
                w.push_back(i == j ? int(events.size()) - 1 : int(events.size()));
                if (i != j)
                    events.push_back({j, -1, sources[j], 1});
                visit(2);
                if (i != j)
                    events.pop_back();
                w.pop_back();
            }
        w.pop_back();
        events.pop_back();
    }
}

struct ComplexSum {
    Sum re, im;
    void add(Complex z, Jet x, int marks) {
        if (marks == 1)
            x = {0, 0, 0, x.v};
        if (marks == 2)
            x = {0, 0, 0, 0, 2 * x.v};
        re.add(x * z.real());
        if (z.imag() != 0)
            im.add(x * z.imag());
    }
};
struct ArcTable {
    struct Row {
        int a, b, marks;
        std::vector<ComplexSum> amplitudes;
    };
    std::vector<Row> rows;
    std::map<std::array<int, 3>, int> index;
    // For the common ladder spacing the energy lists are integer histograms.
    struct Hash {
        std::size_t operator()(std::pair<std::uint64_t, std::uint64_t> p) const {
            return p.first * 11400714819323198485ULL + p.second;
        }
    };
    std::unordered_map<std::pair<std::uint64_t, std::uint64_t>, int, Hash> packed;
};

// Keep arc labels distinct until both detached traces are available.
// The common time integral concatenates the two shuffled lists. Each
// occurrence of a cut edge appears as two endpoint operators, but the
// joined list loses exactly two intervals. Intervals therefore supplies
// the sign and time-origin factor for the ORIGINAL number of events.
template <class Engine> class TwoCuts {
    Engine &solver;
    bool *attempted;
    const int edges;
    using Pair = std::pair<int, int>;
    struct Channel {
        int a, b;
        Real c;
    };
    std::map<int, std::vector<Channel>> channels;
    std::map<std::vector<int>, ArcTable> cache;
    std::map<Arc, int> ids;
    std::vector<const Arc *> lists;
    std::map<Pair, std::vector<Pair>> shuffles;
    std::map<int, Grid> weights[2];
    std::map<std::array<int, 4>, Grid> integrals[2];
    ArcTable *building = nullptr;
    int split = 0, source = 0;
    std::size_t workspace = 0;
    // A common level spacing permits an exact packed histogram instead
    // of a vector. Its union is one integer addition, with no carries.
    using Packed = std::uint64_t;
    std::map<Packed, int> packed_ids;
    std::vector<Packed> keys;
    std::unordered_map<Packed, Grid> fast_weights[2];
    int packed_id(Packed key) {
        auto [it, fresh] = packed_ids.try_emplace(key);
        if (fresh) {
            solver.reserve(160);
            it->second = keys.size();
            keys.push_back(key);
        }
        return it->second;
    }
    static Arc unpack(Packed x, Real gap) {
        Arc arc;
        for (int k = 0; x; x >>= 4, ++k)
            arc.insert(arc.end(), x & 15, k * gap);
        return arc;
    }
    bool forced() const {
        return solver.p.r.two_cuts == Mode::Force;
    }
    int intern(Arc a) {
        auto [it, fresh] = ids.try_emplace(std::move(a), int(lists.size()));
        if (fresh) {
            solver.reserve(192 + it->first.capacity() * sizeof(Real));
            lists.push_back(&it->first);
        }
        return it->second;
    }
    int record(int i, int j) {
        auto [it, fresh] = building->index.try_emplace({i, j, source}, int(building->rows.size()));
        if (fresh) {
            int count = Engine::constant_arcs ? 1 : solver.nt;
            solver.reserve(320 + count * sizeof(ComplexSum));
            building->rows.push_back({i, j, source, std::vector<ComplexSum>(count)});
        }
        return it->second;
    }
    const std::vector<Pair> &shuffle(int a, int b) {
        auto [it, fresh] = shuffles.try_emplace(std::minmax(a, b));
        if (fresh) {
            solver.reserve(128);
            auto terms = keys.empty() ? shuffle_arcs(*lists[a], *lists[b])
                                      : shuffle_arcs(unpack(keys[a], 1), unpack(keys[b], 1));
            for (auto &[nodes, n] : terms) {
                solver.reserve(2 * sizeof(Pair));
                if (keys.empty())
                    it->second.emplace_back(intern(nodes), n);
                else {
                    Packed key = 0;
                    for (auto level : nodes)
                        key += Packed(1) << (4 * int(level));
                    it->second.emplace_back(packed_id(key), n);
                }
            }
        }
        return it->second;
    }
    // General path amplitudes are independent of beta. Group products
    // before evaluating a temperature grid. Zeeman traces already include
    // temperature-dependent sums over starting levels and cannot use this.
    using Join = std::array<int, 4>;
    struct JoinHash {
        std::size_t operator()(const Join &key) const {
            std::size_t h = 0;
            for (int i : key)
                h = (h ^ i) * 1099511628211ULL;
            return h;
        }
    };
    using Joined = std::unordered_map<Join, Sum, JoinHash>;
    std::size_t join_peak = 0;
    void charge_join(std::size_t count, std::size_t merged) {
        const auto need = count * (sizeof(Sum) + 128) + merged * (sizeof(Sum) + 384);
        if (need > join_peak) {
            solver.reserve(need - join_peak);
            join_peak = need;
        }
    }
    void evaluate_joined(const Joined &joined, bool open, std::vector<Sum> &sum) {
        std::map<Arc, Sum> merged;
        for (auto &[key, z] : joined) {
            const auto &u = shuffle(key[0], key[1]), &v = shuffle(key[2], key[3]);
            auto value = z.get();
            for (auto [i, x] : u)
                for (auto [j, y] : v) {
                    Arc nodes;
                    if (!keys.empty())
                        nodes = unpack(keys[i] + keys[j], solver.gap);
                    else {
                        nodes = *lists[i];
                        nodes.insert(nodes.end(), lists[j]->begin(), lists[j]->end());
                        std::sort(nodes.begin(), nodes.end());
                    }
                    auto [pos, fresh] = merged.try_emplace(std::move(nodes));
                    if (fresh)
                        charge_join(joined.size(), merged.size());
                    pos->second.add(value * (x * y));
                }
        }
        for (auto &[nodes, amp] : merged) {
            ++solver.stats.tables;
            Intervals d(nodes);
            for (int k = 0; k < solver.nt; ++k) {
                auto beta = solver.p.r.betas[k];
                Jet z = amp.get();
                if (solver.p.conserved) {
                    z.s *= beta;
                    z.ss *= beta * beta;
                }
                sum[k].add(z * d.weight(beta, open));
            }
        }
    }

    Grid scratch;
    const Grid &integral(const ArcTable::Row &l, const ArcTable::Row &r, bool open) {
        if (!keys.empty()) {
            const auto &a = shuffle(l.a, r.a), &b = shuffle(l.b, r.b);
            bool single = a.size() == 1 && b.size() == 1 && a[0].second == 1 && b[0].second == 1;
            if (!single)
                scratch.assign(solver.nt, Jet{});
            for (auto [i, x] : a)
                for (auto [j, y] : b) {
                    auto key = keys[i] + keys[j];
                    auto [it, fresh] = fast_weights[open].try_emplace(key);
                    if (fresh) {
                        solver.reserve(192 + sizeof(Jet) * solver.nt);
                        Intervals d(unpack(key, solver.gap));
                        it->second.reserve(solver.nt);
                        for (auto t : solver.p.r.betas)
                            it->second.push_back(d.weight(t, open));
                        ++solver.stats.tables;
                    }
                    if (single)
                        return it->second;
                    for (int k = 0; k < solver.nt; ++k)
                        scratch[k] = scratch[k] + it->second[k] * (x * y);
                }
            return scratch;
        }
        Pair f = std::minmax(l.a, r.a), g = std::minmax(l.b, r.b);
        if (f > g)
            std::swap(f, g);
        auto [it, fresh] = integrals[open].try_emplace({f.first, f.second, g.first, g.second});
        if (!fresh)
            return it->second;
        solver.reserve(128 + sizeof(Jet) * solver.nt);
        std::vector<Sum> sums(solver.nt);
        const auto &a = shuffle(f.first, f.second);
        const auto &b = shuffle(g.first, g.second);
        for (auto [i, x] : a)
            for (auto [j, y] : b) {
                Arc nodes = *lists[i];
                nodes.insert(nodes.end(), lists[j]->begin(), lists[j]->end());
                std::sort(nodes.begin(), nodes.end());
                auto [pos, new_weight] = weights[open].try_emplace(intern(std::move(nodes)));
                if (new_weight) {
                    solver.reserve(128 + 2 * sizeof(Jet) * solver.nt);
                    Intervals d(*lists[pos->first]);
                    for (auto t : solver.p.r.betas)
                        pos->second.push_back(d.weight(t, open));
                    ++solver.stats.tables;
                }
                for (int t = 0; t < solver.nt; ++t)
                    sums[t].add(pos->second[t] * (x * y));
            }
        auto &result = it->second;
        result.reserve(solver.nt);
        for (auto &s : sums)
            result.push_back(s.get());
        return result;
    }
    const std::vector<Channel> &ends(int id) {
        auto [it, fresh] = channels.try_emplace(id);
        if (fresh) {
            solver.reserve(128);
            solver.endpoints(
                id, false,
                [&](int a, int b, Real c) {
                    solver.reserve(2 * sizeof(Channel));
                    it->second.push_back({a, b, c});
                },
                true);
        }
        return it->second;
    }
    const ArcTable &side(const Events &e, Event first, Event second, unsigned sites,
                         int derivatives) {
        std::vector<int> key{first.id, second.id, int(sites), derivatives};
        for (auto x : e)
            key.push_back(x.id * 16 + x.count);
        auto [it, fresh] = cache.try_emplace(key);
        if (!fresh) {
            ++solver.stats.cut_hits;
            return it->second;
        }
        solver.reserve(448 + key.size() * sizeof(int));
        building = &it->second;
        arc_words(e, first, second, sites, solver.p.conserved ? 0 : derivatives, solver.sources,
                  [&](const Events &op, const auto &w, int k, int marks) {
                      split = k;
                      source = marks;
                      solver.arc_word(op, w, *this);
                  });
        building = nullptr;
        return it->second;
    }
    // For two distinct links require a cycle. Otherwise two single
    // bridges sharing one side could be misreported as a loop.
    static unsigned component(const Events &e, int i, int j, int root) {
        unsigned part = 1u << root, prev;
        do {
            prev = part;
            for (auto x : e)
                if (x.v >= 0 && x.id != i && x.id != j) {
                    unsigned uv = (1u << x.u) | (1u << x.v);
                    if (part & uv)
                        part |= uv;
                }
        } while (part != prev);
        return part;
    }
    struct Cut {
        int i = -1, j = -1;
        unsigned left = 0;
    };
    Cut choose(const Events &e, unsigned sites, int degree) const {
        Cut best;
        int score = INT_MAX;
        for (auto a : e) {
            if (a.v < 0 || a.count > 2)
                continue;
            for (auto b : e) {
                if (b.v < 0 || b.id < a.id)
                    continue;
                if (a.id == b.id ? a.count != 2 : (a.count != 1 || b.count != 1))
                    continue;
                unsigned left = component(e, a.id, b.id, a.u);
                if ((left & (1u << a.v)) || ((left >> b.u) & 1) == ((left >> b.v) & 1))
                    continue;
                if (a.id != b.id && component(e, a.id, b.id, a.v) != (sites ^ left))
                    continue;
                int l = 0;
                for (auto x : e)
                    if (x.id != a.id && x.id != b.id && (left & (1u << x.u)))
                        l += x.count;
                int cost = 32 * std::abs(degree - 2 - 2 * l) +
                           std::abs(std::popcount(left) - std::popcount(left ^ sites));
                if (cost < score) {
                    best = {a.id, b.id, left};
                    score = cost;
                }
            }
        }
        return best;
    }

  public:
    TwoCuts(Engine &s, bool *flag) : solver(s), attempted(flag), edges(s.g.edges.size()) {}
    ArcTable::Row &row(int id) {
        return building->rows[id];
    }
    int nodes(const Real *e, int n) {
        Arc a(e + 1, e + split + 1), b(e + split + 1, e + n);
        b.push_back(e[0]);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        return record(intern(std::move(a)), intern(std::move(b)));
    }
    int packed(std::uint64_t profile, int n) {
        std::uint64_t a = 0, b = 0;
        for (int j = 0; j < n; ++j, profile >>= 4)
            (j > 0 && j <= split ? a : b) += std::uint64_t(1) << (4 * (profile & 15));
        auto [it, fresh] = building->packed.try_emplace({a, b});
        if (fresh) {
            solver.reserve(96);
            it->second = record(packed_id(a), packed_id(b));
        }
        return it->second;
    }
    bool evaluate(const Events &e, unsigned sites, int derivatives, bool open, Grid &out) {
        if (!attempted || solver.p.r.two_cuts == Mode::Off || edges < 2)
            return false;
        int degree = 0;
        for (auto x : e)
            degree += x.count;
        auto [i, j, left] = choose(e, sites, degree);
        if (i < 0)
            return false;
        if (!forced() && !solver.try_cut(e, degree, derivatives)) {
            ++solver.stats.cut_skips;
            ++solver.stats.cut_work_skips;
            return false;
        }
        *attempted = true;
        // At most binomial(m-2,floor((m-2)/2)) paths, frontier and
        // temporary grid storage. Charge the peak, not the sum over cuts.
        std::size_t scratch_bytes =
            4096 + sizeof(Sum) * solver.nt * 3 + (1 << (degree + derivatives)) * 256;
        if (scratch_bytes > workspace) {
            solver.reserve(scratch_bytes - workspace);
            workspace = scratch_bytes;
        }
        Events l, r;
        for (auto x : e)
            if (x.id != i && x.id != j)
                (left & (1u << x.u) ? l : r).push_back(x);
        auto x = solver.g.edges[i], y = solver.g.edges[j];
        bool swap = !(left & (1u << y.u));
        if (swap)
            std::swap(y.u, y.v);
        const auto &one = ends(i), &two = ends(j);
        solver.stats.max_cut_channels =
            std::max({solver.stats.max_cut_channels, one.size(), two.size()});
        if (one.empty() || two.empty())
            return false;
        // Two independent endpoint indices can erase the savings on
        // a high-rank link. Do not start a quadratic cache by default.
        if (!forced() && one.size() > 256 / two.size()) {
            ++solver.stats.cut_skips;
            ++solver.stats.cut_channel_skips;
            return false;
        }
        const int amplitudes = Engine::constant_arcs ? 1 : solver.nt;
        if (!forced() && one.size() * two.size() >
                             solver.p.budget / (1024 + 2 * amplitudes * sizeof(ComplexSum))) {
            ++solver.stats.cut_skips;
            ++solver.stats.cut_memory_skips;
            return false;
        }
        std::vector<Sum> sum(solver.nt);
        Joined joined;
        for (auto a : one)
            for (auto b : two) {
                // Exchanging the two copies on BOTH sides is t -> beta-t.
                // A charge sampled at the marked origin need only commute
                // with the assembled link, not with each individual channel.
                bool fold = i == j && !solver.p.conserved;
                if (fold && a.a > b.a)
                    continue;
                if (swap)
                    std::swap(b.a, b.b);
                const auto &u = side(l, {x.u, -1, a.a, 1}, {y.u, -1, b.a, 1}, left, derivatives);
                if (u.rows.empty())
                    continue;
                const auto &v =
                    side(r, {x.v, -1, a.b, 1}, {y.v, -1, b.b, 1}, sites ^ left, derivatives);
                Real coeff = a.c * b.c / (i == j && (!fold || a.a == b.a) ? 2 : 1);
                for (auto &s : u.rows)
                    for (auto &t : v.rows) {
                        if (s.marks + t.marks > derivatives)
                            continue;
                        ++solver.stats.arc_pairs;
                        auto amplitude = [&](int k) {
                            auto &m = s.amplitudes[k], &n = t.amplitudes[k];
                            // The reversed word supplies the conjugate. Never
                            // discard the imaginary part of a detached side.
                            return m.re.get() * n.re.get() - m.im.get() * n.im.get();
                        };
                        if constexpr (Engine::constant_arcs) {
                            Pair f = std::minmax(s.a, t.a), g = std::minmax(s.b, t.b);
                            if (f > g)
                                std::swap(f, g);
                            auto [pos, fresh] =
                                joined.try_emplace(Join{f.first, f.second, g.first, g.second});
                            if (fresh)
                                charge_join(joined.size(), 0);
                            pos->second.add(amplitude(0) * coeff);
                        } else {
                            const auto &w = integral(s, t, open);
                            for (int k = 0; k < solver.nt; ++k)
                                sum[k].add(amplitude(k) * w[k] * coeff);
                        }
                    }
            }
        if constexpr (Engine::constant_arcs)
            evaluate_joined(joined, open, sum);
        (i == j ? solver.stats.double_cuts : solver.stats.loop_cuts)++;
        out.resize(solver.nt);
        for (int k = 0; k < solver.nt; ++k)
            out[k] = sum[k].get();
        return true;
    }
};
} // namespace glc::strong
