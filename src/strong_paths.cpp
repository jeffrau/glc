#include "strong_bridges.hpp"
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
// transitions() visits increasing columns and rows, appending the
// conjugate immediately after every off-diagonal entry.
bool matches_moves(const FactoredOperator &candidate, const Moves &moves) {
    const int a = moves.dims[0], n = a * moves.dims[2];
    std::size_t k = 0;
    for (int j = 0; j < n; ++j)
        for (auto [i, z] : candidate.column(j)) {
            if (i < j)
                continue;
            if (k >= moves.entries.size())
                return false;
            const auto &m = moves.entries[k];
            auto [l, u, r, v] = m.levels;
            if (j != l + a * r || i != u + a * v || z != m.value)
                return false;
            k += 1 + (i != j);
        }
    return k == moves.entries.size();
}
// The lower triangle of a Kronecker product is ordered by the right
// transition first. Completing BOTH factors independently may therefore
// change retained entries. Reconstruct the completion of the PRODUCT.
// All matrices below are proposals until matches_moves checks the entire
// assembled sum against the accepted sparse stream.
bool repair_factors(FactoredOperator &out, const FactoredOperator &bond, const Moves &moves,
                    std::vector<bool> &l, std::vector<bool> &r, Real floor, bool pair,
                    std::size_t limit) {
    const int a = moves.dims[0], b = moves.dims[2];
    out.factors.clear();
    auto put = [&](Real c, const Matrix &x, const Matrix &y) {
        if (c && !x.isZero(0) && !y.isZero(0)) {
            if (out.factors.size() >= limit || !x.allFinite() || !y.allFinite())
                return false;
            out.factors.push_back({c, x, y});
        }
        return true;
    };

    // A joint entry can be absent despite both local entries being
    // active. Cover these holes by a bounded number of local transitions.
    // Replace each chosen slice in full, never subtract nearly equal terms.
    using Hole = std::pair<int, int>;
    std::vector<Hole> holes;
    auto key = [](int i, int j, int d) { return std::min(i, j) * d + std::max(i, j); };
    if (floor)
        for (int j = 0; j < a * b; ++j)
            for (auto [i, z] : bond.column(j)) {
                if (i < j || !l[(j % a) * a + i % a] || !r[(j / a) * b + i / a])
                    continue;
                if (i == j)
                    z = z.real();
                if (z != Complex{} && std::abs(z) <= floor) {
                    if (holes.size() == 256)
                        return false;
                    holes.emplace_back(key(i % a, j % a, a), key(i / a, j / a, b));
                }
            }
    const Complex I(0, 1);
    while (!holes.empty()) {
        // Prefer the slice covering the most outstanding entries.
        std::map<std::pair<bool, int>, int> counts;
        for (auto [x, y] : holes) {
            ++counts[{false, x}];
            ++counts[{true, y}];
        }
        auto [right, id] =
            std::max_element(counts.begin(), counts.end(), [](const auto &x, const auto &y) {
                return x.second < y.second;
            })->first;
        int d = right ? b : a, other = right ? a : b, i = id % d, j = id / d;
        Matrix unit = Matrix::Zero(d, d), part = Matrix::Zero(other, other);
        unit(i, j) = 1;
        for (auto &m : moves.entries) {
            auto [u, v, x, y] = m.levels;
            if (!l[u * a + v] || !r[x * b + y])
                continue;
            if (right && y == i && x == j)
                part(v, u) = m.value;
            if (!right && v == i && u == j)
                part(y, x) = m.value;
        }
        auto slice = [&](Real c, const Matrix &u, const Matrix &v) {
            return right ? put(c, v, u) : put(c, u, v);
        };
        if (i == j) {
            if (!slice(1, unit, part))
                return false;
        } else if (pair) {
            // The two-crossing trace retains complex amplitudes until
            // both sides join. Supply the two adjoint channels directly.
            if (!slice(1, unit, part) || !slice(1, unit.adjoint(), part.adjoint()))
                return false;
        } else {
            // A one-point trace needs Hermitian endpoints. Split the
            // opposite matrix into disjoint triangles before completion
            // so adding the adjoint cannot erase a small component.
            Matrix x = unit + unit.adjoint(), y = I * (unit - unit.adjoint());
            Matrix lower = part.triangularView<Eigen::StrictlyLower>();
            lower.diagonal() = part.diagonal().real();
            Matrix upper = part - lower;
            for (const auto *q : {&lower, &upper})
                if (!slice(Real(.5), x, *q + q->adjoint()) ||
                    !slice(Real(-.5), y, I * (*q - q->adjoint())))
                    return false;
        }
        auto &mask = right ? r : l;
        mask[i * d + j] = mask[j * d + i] = false;
        std::erase_if(holes, [&](Hole h) { return (right ? h.second : h.first) == id; });
    }

    auto masked = [](Matrix x, const std::vector<bool> &keep) {
        for (int k = 0; k < x.size(); ++k)
            if (!keep[k])
                x.data()[k] = 0;
        return x;
    };
    auto hermitian = [](const Matrix &x) {
        Matrix h = x.selfadjointView<Eigen::Lower>();
        h.diagonal() = x.diagonal().real();
        return h;
    };
    for (auto &f : bond.factors) {
        const Real c = f.c.real();
        Matrix x = masked(f.left.dense(), l), y = masked(f.right.dense(), r);
        Matrix h = hermitian(x), k = hermitian(y);
        if (!put(c, h, k))
            return false;
        // For a strictly lower right transition we need the original
        // X, including its upper triangle. Add the tensor product of R and L and its adjoint
        // using two Hermitian channels, R=X-H and L=lower(Y).
        Matrix diff = x - h, low = y.triangularView<Eigen::StrictlyLower>();
        if (!put(c / 2, diff + diff.adjoint(), low + low.adjoint()) ||
            !put(-c / 2, I * (diff - diff.adjoint()), I * (low - low.adjoint())))
            return false;
        // On the right diagonal keep the imaginary part of Y until
        // after multiplication by X, including Re(X_ii Y_jj).
        Matrix diag = y.diagonal().imag().asDiagonal();
        if (!put(c, hermitian(I * x), diag))
            return false;
    }
    return !out.factors.empty() && matches_moves(out, moves);
}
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
    bool binary = true, packed_arcs = true;
    std::map<int, std::vector<int>> quanta;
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
    TwoCuts<Paths> *cross = nullptr, *arc = nullptr;
    bool try_cut(const Events &e, int degree, int derivatives) const {
        // Cost proxy for a closed word. A repeated, dense interaction
        // can already justify a split at low order. A diagonal one rarely does.
        Real work = 1;
        for (auto x : e) {
            auto &op = ops[x.id];
            Real b = Real(op.entries.size()) / (op.dims[0] * op.dims[2]);
            for (int j = 0; j < x.count; ++j)
                work *= b;
        }
        if (!p.conserved && derivatives)
            work *= degree * degree * e.size() * e.size();
        // Both routes now evaluate temperatures only after grouping equal
        // interval profiles. The cost of tracing a word is paid once.
        return work >= (packed_arcs ? 512 : 4096);
    }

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
        // Integer arcs are valid only for exactly equal energy multiples
        // whose sum fits a nibble. Never round a level into degeneracy.
        int top = 0;
        for (int a : basis) {
            int peak = 0;
            auto &row = quanta[a];
            row.clear();
            for (Real x : p.energy[a]) {
                int k = 0;
                while (k < 16 && k * gap != x)
                    ++k;
                row.push_back(k);
                peak = std::max(peak, k);
            }
            top += peak;
        }
        packed_arcs = top < 16;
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
                        return onsite(m,
                                      p.clean_rotation[basis[site]] ? rotation_error(m.norm()) : 0);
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
    Nodes energies() const {
        Nodes node{};
        // Sum in vertex order, so reversing a path gives the
        // same floating-point key for the conjugate trace.
        for (int i = 0; i < intervals; ++i) {
            int k = vertex_order[i];
            Real e = p.energy[labels[k]][slot[k]];
            for (unsigned b = time_bits[k]; b; b &= b - 1)
                node[std::countr_zero(b)] += e;
        }
        return node;
    }
    template <bool Binary, bool Charge, class X>
    void walk(int pos, X amplitude, std::uint64_t packed, Real charge) {
        if (pos == table->length) {
            ++stats.paths;
            if (arc) {
                ArcTable::Row *row;
                if constexpr (Binary)
                    row = &arc->row(arc->packed(packed, table->length));
                else if (packed_arcs) {
                    std::uint64_t seq = 0;
                    for (int i = 0; i < intervals; ++i) {
                        auto val = std::uint64_t(quanta.at(labels[i])[slot[i]]);
                        for (unsigned mask = time_bits[i]; mask; mask &= mask - 1)
                            seq += val << (4 * std::countr_zero(mask));
                    }
                    row = &arc->row(arc->packed(seq, table->length));
                } else {
                    auto node = energies();
                    row = &arc->row(arc->nodes(node.data(), table->length));
                }
                row->amplitudes[0].add(amplitude, Jet{1, 0, 0, charge, charge * charge},
                                       row->marks);
                return;
            }
            if constexpr (Binary) {
                std::uint64_t key = 0;
                for (int i = 0; i < table->length; ++i, packed >>= 4)
                    key += std::uint64_t(1) << ((packed & 15) * 4);
                auto [it, newkey] = table->binary.try_emplace(key);
                if (newkey)
                    check_table();
                it->second.add(amplitude, charge);
            } else {
                auto node = energies();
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
        std::vector<int> counts;
        for (auto &e : events)
            counts.push_back(e.count);
        cyclic_words(counts, [&](const auto &w, int copies) {
            dest.length = w.size();
            word(events, w, scale / copies);
        });
    }
    Grid evaluate(const Table &t, bool open = false) {
        std::vector<Sum> values(nt);
        stats.tables += t.size();
        auto add = [&](const Amplitude &amp, std::vector<Real> energies) {
            auto x = amp.z + amp.err;
            if (std::abs(x.imag()) > 1e-11L * amp.scale)
                throw std::runtime_error("nonreal closed trace in strong coupling");
            Intervals f(std::move(energies));
            for (int j = 0; j < nt; ++j) {
                Real beta = p.r.betas[j];
                Jet w = f.weight(beta, open);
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

    // Use the already validated and assembled transition matrix, including
    // interference between products. H_kl is a block on the opposite site.
    // Its Hermitian and anti-Hermitian parts pair with X_kl and Y_kl.
    // This also works for complex factors which are not Hermitian alone.
    template <class Emit> void endpoints(int id, bool shorter_right, Emit emit, bool pair = false) {

        auto [u, v, term] = g.edges[id];
        const auto &bond = p.model.terms[term];
        auto add = [&](const Matrix &a, const Matrix &b, Real c) {
            if (a.isZero(0) || b.isZero(0) || !c)
                return;
            if (!a.imag().isZero(0) || !b.imag().isZero(0))
                real = false;
            int l = onsite(a), r = onsite(b);
            emit(l, r, c);
        };
        stats.max_input_factors = std::max(stats.max_input_factors, bond.factors.size());
        auto compact = [&] {
            const int a = ops[id].dims[0], b = ops[id].dims[2];
            auto count = bond.factors.size();
            if (count > 1 && (count > 16 || count >= std::size_t(std::min(a, b))))
                return false;
            Real scale = 0, peak = 0;
            bool check = !bond.filters.empty() || transition_error(p, bond) != 0;
            for (auto &f : bond.factors) {
                if (f.c.imag())
                    return false;
                auto &x = f.left.dense(), &y = f.right.dense();
                check |= x != x.adjoint() || y != y.adjoint();
                scale += std::abs(f.c) * x.cwiseAbs().maxCoeff() * y.cwiseAbs().maxCoeff();
            }
            for (auto &m : ops[id].entries)
                peak = std::max(peak, std::abs(m.value));
            // Large cancelling factors make separate contractions unstable.
            if (!peak || !std::isfinite(scale) || scale > 4 * peak)
                return false;
            if (!check) {
                for (auto &f : bond.factors)
                    add(f.left.dense(), f.right.dense(), f.c.real());
                return true;
            }
            // A local entry unused by EVERY retained product transition
            // can be deleted from all factors. This proposes a short link
            // even if rotation introduced small entries on forbidden rows.
            const std::size_t left = std::size_t(a) * a, right = std::size_t(b) * b;
            const std::size_t scratch = (left + right) * (1 + (count + 1) * sizeof(Complex)) +
                                        std::size_t(a) * b * 512 + count * 512;
            if (scratch > byte_limit - bytes)
                return false;
            stats.memory = std::max(stats.memory, bytes + scratch);
            std::vector<bool> l(left), r(right);
            for (auto &m : ops[id].entries) {
                auto [i, j, k, h] = m.levels;
                l[i * a + j] = r[k * b + h] = true;
            }
            auto project = [](const Matrix &x, const std::vector<bool> &keep) {
                Matrix y = x.selfadjointView<Eigen::Lower>();
                for (int j = 0; j < y.cols(); ++j) {
                    y(j, j) = y(j, j).real();
                    for (int i = 0; i < y.rows(); ++i)
                        if (!keep[j * y.rows() + i])
                            y(i, j) = 0;
                }
                return y;
            };
            FactoredOperator proposal;
            proposal.sites = bond.sites;
            for (auto &f : bond.factors)
                proposal.factors.push_back(
                    {f.c, project(f.left.dense(), l), project(f.right.dense(), r)});
            // Candidate columns have no filter or floor. The factors are
            // Hermitian by construction, so equality of the complete lower
            // triangle proves both directions. Include absent entries by
            // comparing the ordered sparse streams and their lengths.
            std::size_t extra = 0;
            if (!matches_moves(proposal, ops[id])) {
                ++stats.factor_mismatches;
                if (!p.r.compact_corrections || !bond.filters.empty())
                    return false;
                const auto limit = std::min(max_repaired_channels, std::min(left, right) - 1);
                extra = (left + right) * (2 * limit + 10) * sizeof(Complex) + 98304;
                if (extra > byte_limit - bytes - scratch)
                    return false;
                stats.memory = std::max(stats.memory, bytes + scratch + extra);
                auto repair = [&] {
                    return repair_factors(proposal, bond, ops[id], l, r, transition_error(p, bond),
                                          pair, limit);
                };
                if (p.repairs) {
                    auto &entry = p.repairs[2 * term + int(pair)];
                    std::call_once(entry.checked, [&] {
                        if (repair())
                            entry.factors = std::move(proposal.factors);
                    });
                    if (entry.factors.empty())
                        return false;
                    proposal.factors = entry.factors;
                } else if (!repair())
                    return false;
                ++stats.corrected_links;
                stats.max_corrected_channels =
                    std::max(stats.max_corrected_channels, proposal.factors.size());
            }
            ++stats.certified_links;
            // The projected matrices are still live while we allocate the
            // endpoint moves. Retain only the latter after this call.
            reserve(scratch + extra);
            for (auto &f : proposal.factors)
                add(f.left.dense(), f.right.dense(), f.c.real());
            bytes -= scratch + extra;
            return true;
        };
        if (compact()) {
            ++stats.compact_links;
            return;
        }
        ++stats.matrix_unit_links;
        int a = ops[id].dims[0], b = ops[id].dims[2];
        bool reverse = a > b || (a == b && shorter_right);
        if (reverse)
            std::swap(a, b);
        // Group only occupied matrix units, then build one pair of
        // endpoint operators at a time. Never materialize the full bond.
        const int i = reverse ? 2 : 0, j = 2 - i;
        using Pair = std::pair<int, int>;
        std::map<Pair, std::vector<std::size_t>> blocks;
        reserve(4 * sizeof(Complex) * (std::size_t(a) * a + std::size_t(b) * b) +
                160 * ops[id].entries.size());
        for (std::size_t n = 0; n < ops[id].entries.size(); ++n) {
            auto &m = ops[id].entries[n];
            if (m.levels[i + 1] >= m.levels[i])
                blocks[{m.levels[i + 1], m.levels[i]}].push_back(n);
        }
        for (auto &[pair, group] : blocks) {
            auto [k, l] = pair;
            Matrix unit = Matrix::Zero(a, a), part = Matrix::Zero(b, b);
            for (auto n : group) {
                auto &m = ops[id].entries[n];
                part(m.levels[j + 1], m.levels[j]) = m.value;
            }
            auto channel = [&](const Matrix &right) {
                if (reverse)
                    add(right, unit, 1);
                else
                    add(unit, right, 1);
            };
            unit(k, l) = unit(l, k) = 1;
            if (k == l)
                channel(part);
            else {
                channel((part + part.adjoint()) * Real(.5));
                unit(k, l) = Complex(0, 1);
                unit(l, k) = Complex(0, -1);
                channel((part - part.adjoint()) * Complex(0, -.5));
            }
        }
    }

    static constexpr bool constant_arcs = true;
    void arc_word(const Events &op, const std::vector<int> &w, TwoCuts<Paths> &a) {
        Table t;
        t.length = w.size();
        t.charge = p.conserved;
        table = &t;
        arc = &a;
        word(op, w, 1);
        arc = nullptr;
        table = nullptr;
    }
    Grid fragment(const Events &e, unsigned sites, int derivatives) {
        Grid cut;
        if (cross->evaluate(e, sites, derivatives, true, cut))
            return cut;
        // Keep only one energy histogram live, as in the workspace check.
        Grid z;
        {
            Table t;
            t.charge = p.conserved;
            accumulate(t, e);
            z = evaluate(t, true);
        }
        if (!p.conserved)
            for (int d = 1; d <= derivatives; ++d) {
                Table t;
                for (unsigned mask = sites; mask; mask &= mask - 1) {
                    int i = std::countr_zero(mask);
                    Events a = e;
                    a.push_back({i, -1, sources[i], 1});
                    if (d == 1) {
                        accumulate(t, a);
                        continue;
                    }
                    // Distinct sites permit two assignments. On one
                    // site the two events are already labelled.
                    for (unsigned rest = mask; rest; rest &= rest - 1) {
                        int j = std::countr_zero(rest);
                        a.push_back({j, -1, sources[j], 1});
                        accumulate(t, a, i == j ? 1 : 2);
                        a.pop_back();
                    }
                }
                auto x = evaluate(t, true);
                for (int k = 0; k < nt; ++k)
                    (d == 1 ? z[k].s : z[k].ss) = x[k].v;
            }
        return z;
    }

    std::vector<Grid> run(bool *attempted) {
        BridgePlan plan(*this,
                        p.bridges || !p.r.limits.thermal_bridge_responses ? nullptr : attempted);
        TwoCuts two(*this, attempted);
        cross = &two;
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
            const bool factored = plan.evaluate(e, z) ||
                                  (!cut && two.evaluate(e, sites, p.r.source ? 2 : 0, false, z));
            if (!factored && (!cut || ends.empty())) {
                Table t;
                t.charge = p.conserved;
                accumulate(t, e);
                z = evaluate(t);
            }
            if (!factored && !sources.empty() && (!p.conserved || (cut && !ends.empty()))) {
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
    return trace_support<Paths>(p, g, s);
}
} // namespace glc::strong
