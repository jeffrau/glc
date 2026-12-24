#pragma once
#include "abstract_trace.hpp"
namespace glc::abstract_ht {
// High-vertex graphs have few independent loops. Enumerate the multiplicity
// of each bond directly and take the connected trace of that labelled word.
// A mark at equal time is a single event. Two Kubo marks are distinct events.
// A simultaneous pi rotation forces the XOR of Cartesian labels to vanish
// at each site, for every spin. Thus only non-tree labels are free.
struct Word {
    int v, spin;
    struct Event {
        int a, b, color;
        Exchange weight{};
    };
    Event events[capacity];
    int count = 0;
    using Bits = std::uint64_t;
    Bits charge(int k) const {
        auto [a, b, c, weight] = events[k];
        return (Bits(c) << (2 * a)) ^ (b < 0 ? 0 : (Bits(c) << (2 * b)));
    }
    static int epsilon(int a, int b) {
        return (a % 3) + 1 == b ? 1 : -1;
    }

    // Sum the traces of all orderings. Monochromatic vertices are scalars.
    // Pauli words and spin-one triples change only by a sign on swapping
    // different labels. Higher spin-one vertices use the three Cartesian
    // basis vectors, (S_a)_{bc} = -i epsilon_{abc}. Prefix XOR determines
    // the current axis given its initial value.
    Wide moment(unsigned mask) const {
        int m = std::popcount(mask);
        unsigned incident[capacity]{}, colors[capacity]{}, projectors = 0;
        for (unsigned q = mask; q; q &= q - 1) {
            int k = std::countr_zero(q);
            auto [a, b, c, weight] = events[k];
            if (a == b)
                projectors |= 1u << k;
            for (int x : {a, b})
                if (x >= 0) {
                    incident[x] |= 1u << k;
                    colors[x] |= 1u << c;
                }
        }
        int phase = 0, sign = 1, high[capacity]{}, h = 0, mono = 0, touched = 0;
        unsigned active = 0, swaps[capacity]{};
        for (int i = 0; i < v; ++i)
            if (incident[i]) {
                ++touched;
                if (std::has_single_bit(colors[i])) {
                    ++mono;
                    continue;
                }
                active |= incident[i];
                if (spin == 2 && (std::popcount(incident[i]) > 3 || (incident[i] & projectors))) {
                    high[h++] = i;
                    phase += std::popcount(incident[i] & ~projectors);
                    continue;
                }
                int axis = 0;
                for (auto a = incident[i]; a; a &= a - 1) {
                    int k = std::countr_zero(a), c = events[k].color;
                    if (axis && axis != c) {
                        ++phase;
                        sign *= epsilon(axis, c);
                    }
                    axis ^= c;
                    for (auto b = a & (a - 1); b; b &= b - 1) {
                        int j = std::countr_zero(b);
                        if (events[j].color != c)
                            swaps[k] ^= 1u << j;
                    }
                }
            }
        if (phase & 1)
            return 0;
        if (phase & 2)
            sign = -sign;
        // Omit scalar events from the subset recurrence and restore their
        // interleavings with the factorial quotient below.
        unsigned compact[capacity]{}, anti[capacity]{};
        int num = 0, original[capacity]{};
        for (auto q = active; q; q &= q - 1) {
            int k = std::countr_zero(q);
            compact[k] = 1u << num;
            original[num++] = k;
        }
        for (int i = 0; i < num; ++i)
            for (auto q = swaps[original[i]]; q; q &= q - 1)
                anti[i] |= compact[std::countr_zero(q)];
        auto end = 1u << num;
        std::vector<Count> dp(end);
        std::vector<Bits> prefix;
        int starts = 1;
        if (h) {
            prefix.resize(end);
            for (unsigned q = 1; q < end; ++q)
                prefix[q] = prefix[q & (q - 1)] ^ charge(original[std::countr_zero(q)]);
            for (int l = 0; l < h; ++l)
                starts *= 3;
        }
        Count sum = 0;
        for (int start = 0; start < starts; ++start) {
            Bits init = 0;
            for (int l = 0, x = start; l < h; ++l, x /= 3)
                init |= Bits(1 + x % 3) << (2 * high[l]);
            dp[0] = 1;
            for (unsigned q = 1; q < end; ++q) {
                Count r = 0;
                for (auto a = q; a; a &= a - 1) {
                    int k = std::countr_zero(a);
                    unsigned prev = q ^ (1u << k);
                    if (!dp[prev])
                        continue;
                    int f = (std::popcount(prev & anti[k]) & 1) ? -1 : 1;
                    if (h) {
                        auto [i, j, c, weight] = events[original[k]];
                        for (int l = 0; l < h; ++l)
                            if (high[l] == i || high[l] == j) {
                                int axis = ((init ^ prefix[prev]) >> (2 * high[l])) & 3;
                                // A coincident equal-time pair acts as the real projector S_c^2.
                                f *= axis == c ? 0 : i == j ? 1 : epsilon(axis, c);
                            }
                    }
                    r += f * dp[prev];
                }
                dp[q] = r;
            }
            sum += dp[end - 1];
        }
        Wide t = Wide(sign) * sum * (factorial(m) / factorial(num));
        if (spin == 2) {
            t *= 1 << mono;
            for (int j = touched; j < m; ++j)
                t *= 3;
            // The two independent probe events can leave more vertices
            // than exchange bonds, but never more than total events.
            if (touched > m)
                throw std::logic_error("invalid trace support");
        }
        return t;
    }

    // In the integral ladder basis the letters are 2Sx, 2iSy, 2Sz
    // and (2Sz)^2 (a coincident pair). Trace a product in the specified
    // order. The missing phase of each yy exchange is restored below.
    Wide local_trace(const std::vector<int> &letters) const {
        Wide sum = 0;
        std::vector<Wide> a(spin + 1), b(spin + 1);
        for (int start = 0; start <= spin; ++start) {
            std::fill(a.begin(), a.end(), 0);
            a[start] = 1;
            for (int c : letters) {
                for (int t = 0; t <= spin; ++t) {
                    int z = spin - 2 * t;
                    if (c >= 3)
                        b[t] = a[t] * (c == 3 ? z : z * z);
                    else {
                        b[t] = t ? a[t - 1] * t : 0;
                        if (t < spin)
                            b[t] += a[t + 1] * (spin - t) * (c == 1 ? 1 : -1);
                    }
                }
                a.swap(b);
            }
            sum += a[start];
        }
        return sum;
    }

    // High-vertex graphs have little excess degree. Most sites have
    // identical axes or a single xyz triple, whose trace depends only on
    // permutation parity. Enumerate distinct local words on the remaining
    // sites and count their compatible global interleavings by subset DP.
    Integer ladder_moment(unsigned mask) const {
        const int m = std::popcount(mask);
        unsigned incident[capacity]{}, anti[capacity]{}, active = 0;
        int letter[capacity]{};
        Integer factor = 1;
        for (unsigned bits = mask; bits; bits &= bits - 1) {
            int k = std::countr_zero(bits);
            auto &e = events[k];
            incident[e.a] |= 1u << k;
            if (e.b >= 0)
                incident[e.b] |= 1u << k;
            letter[k] = e.a == e.b ? 4 : e.color;
            if (e.color == 2)
                factor = -factor;
        }
        struct Constraint {
            unsigned mask;
            std::vector<int> word;
        };
        std::vector<Constraint> mixed;
        int touched = 0;
        for (int i = 0; i < v; ++i) {
            if (!incident[i])
                continue;
            ++touched;
            std::vector<int> letters;
            for (auto bits = incident[i]; bits; bits &= bits - 1)
                letters.push_back(letter[std::countr_zero(bits)]);
            bool mono = std::all_of(letters.begin(), letters.end(), [&](int a) {
                return std::min(3, a) == std::min(3, letters.front());
            });
            if (!mono)
                active |= incident[i];
            bool triple = !mono && letters.size() == 3 &&
                          std::find(letters.begin(), letters.end(), 4) == letters.end();
            if (mono || triple) {
                factor *= local_trace(letters);
                if (triple)
                    for (auto bits = incident[i]; bits; bits &= bits - 1)
                        anti[std::countr_zero(bits)] ^= bits & (bits - 1);
            } else {
                std::sort(letters.begin(), letters.end());
                mixed.push_back({incident[i], std::move(letters)});
            }
        }
        if (touched > m)
            throw std::logic_error("invalid ladder trace support");
        for (int i = touched; i < m; ++i)
            factor *= spin + 1;
        factor *= factorial(m) / factorial(std::popcount(active));
        if (!active || !factor)
            return factor;
        std::vector<Count> ways(1u << count);
        auto interleave = [&]() {
            ways[0] = 1;
            for (unsigned q = 0; q != active;) {
                q = (q - active) & active;
                Count total = 0;
                for (unsigned bits = q; bits; bits &= bits - 1) {
                    auto k = std::countr_zero(bits);
                    unsigned prev = q ^ (1u << k);
                    if (!ways[prev])
                        continue;
                    bool ok = true;
                    for (auto &c : mixed)
                        if ((c.mask >> k & 1) &&
                            c.word[std::popcount(prev & c.mask)] != letter[k]) {
                            ok = false;
                            break;
                        }
                    if (ok)
                        total += (std::popcount(prev & anti[k]) & 1) ? -ways[prev] : ways[prev];
                }
                ways[q] = total;
            }
            return ways[active];
        };
        auto visit = [&](auto &&self, std::size_t j) -> Integer {
            if (j == mixed.size())
                return interleave();
            auto &word = mixed[j].word;
            Integer sum = 0;
            do {
                if (auto tr = local_trace(word))
                    sum += Integer(tr) * self(self, j + 1);
            } while (std::next_permutation(word.begin(), word.end()));
            return sum;
        };
        return factor * visit(visit, 0);
    }

    template <class Scalar> Scalar cumulant() const {
        if (!count)
            return 0;
        Bits pivot[2 * capacity]{};
        unsigned basis[2 * capacity]{};
        std::vector<unsigned> sets{0};
        for (int k = 0; k < count; ++k) {
            Bits q = charge(k);
            unsigned v = 1u << k;
            while (q) {
                int a = std::countr_zero(q);
                if (!pivot[a]) {
                    pivot[a] = q;
                    basis[a] = v;
                    break;
                }
                q ^= pivot[a];
                v ^= basis[a];
            }
            if (!q) {
                auto size = sets.size();
                for (std::size_t i = 0; i < size; ++i)
                    sets.push_back(sets[i] ^ v);
            }
        }
        const unsigned full = (1u << count) - 1;
        if (std::find(sets.begin(), sets.end(), full) == sets.end())
            return 0;
        // The independent dependencies have unique leading event bits.
        // XOR of their indices is the index of the symmetric difference.
        std::vector<Scalar> trace(sets.size()), connected(sets.size());
        for (std::size_t i = 1; i < sets.size(); ++i) {
            unsigned q = sets[i];
            if constexpr (std::is_same_v<Scalar, Wide>)
                trace[i] = moment(q);
            else
                trace[i] = ladder_moment(q);
            Scalar t = trace[i];
            if (q & 1)
                for (std::size_t j = 1; j < i; ++j)
                    if ((sets[j] & q) == sets[j] && (sets[j] & 1))
                        t -= choose(std::popcount(q), std::popcount(sets[j])) * connected[j] *
                             trace[i ^ j];
            connected[i] = t;
            if (q == full)
                return t;
        }
        throw std::logic_error("missing full word");
    }

    // Tree edges are chosen in vertex introduction order. The constraints
    // at a leaf fix its parent edge. No assignment with a zero axis exists.
    Integer labels(int free_edge, Bits parity, int bonds) {
        if (free_edge >= v - 1) {
            Integer result = 0;
            for (int c = 1; c <= 3; ++c) {
                if (!events[free_edge].weight[c - 1])
                    continue;
                events[free_edge].color = c;
                result += labels(free_edge - 1, parity ^ charge(free_edge), bonds);
            }
            return result;
        }
        for (int i = v - 1; i > 0; --i) {
            int c = (parity >> (2 * i)) & 3;
            if (!c || !events[i - 1].weight[c - 1])
                return 0;
            events[i - 1].color = c;
            parity ^= charge(i - 1);
        }
        if (parity)
            return 0;
        Integer value = spin > 2 ? cumulant<Integer>() : Integer(cumulant<Wide>());
        for (int k = 0; k < bonds; ++k)
            value *= -events[k].weight[events[k].color - 1];
        return value;
    }
};

inline void word_trace(const Shape &g, const Request &p, Weight &w, int spin) {
    w.words = true;
    int max_events = p.order + (p.equal ? 1 : 0);
    w.workspace = (std::size_t(1) << max_events) * 64 + 65536;
    if (spin > 2)
        w.workspace += (std::size_t(1) << max_events) * 256;
    if (w.workspace > p.limits.dense_bytes_per_worker())
        throw std::length_error("abstract word trace exceeds max_local_workspace_bytes");
    auto run = [&](int i, int j, int marks, Row &row) {
        if (row.empty())
            return;
        Word a{g.v, spin, {}};
        Map lower{}, tree{};
        int n = 0;
        for (int k = 0; k < g.e; ++k) {
            auto [u, v, c] = g.edges[k];
            lower[k] = 1;
            if (!tree[v]) {
                a.events[v - 1] = {u, v, 0, p.exchange[c]};
                tree[v] = 1;
            }
            auto side = g.reach(u, k);
            if ((side >> v & 1) == 0 && (!marks || !(((side >> i) ^ (side >> j)) & 1)))
                ++lower[k];
            n += lower[k];
        }
        auto visit = [&](auto &&self, int k, int power, Count divisor) -> void {
            if (k == g.e) {
                int start = a.count;
                Word::Bits charge = 0;
                if (marks) {
                    a.events[a.count++] = {i, marks == 1 ? j : -1, 3};
                    if (marks == 2)
                        a.events[a.count++] = {j, -1, 3};
                    for (int l = start; l < a.count; ++l)
                        charge ^= a.charge(l);
                }
                Integer val = a.labels(start - 1, charge, start);
                if (val % divisor != 0)
                    throw std::logic_error("nonintegral graph word");
                row[power] += val / divisor;
                a.count = start;
                return;
            }
            auto [u, v, c] = g.edges[k];
            int old = a.count;
            for (int times = 1; times <= lower[k] + int(row.size()) - 1 - power; ++times) {
                divisor *= times;
                if (times != 1 || tree[v] != k + 1)
                    a.events[a.count++] = {u, v, 0, p.exchange[c]};
                if (times >= lower[k])
                    self(self, k + 1, power + times - lower[k], divisor);
            }
            a.count = old;
        };
        tree.fill(0);
        for (int k = 0; k < g.e; ++k)
            if (!tree[g.edges[k].b])
                tree[g.edges[k].b] = k + 1;
        a.count = g.v - 1;
        if (n < int(row.size()))
            visit(visit, 0, n, 1);
    };
    run(0, 0, 0, w.uniform[0]);
    if (p.field == 2) {
        // For a conserved sum all placements of the two insertions agree
        // after summing endpoints. Undo their labelled interleavings.
        auto &row = w.uniform[2];
        for (int i = 0; i < g.v; ++i)
            for (int j = 0; j <= i; ++j) {
                Row piece(row.size());
                run(i, j, 2, piece);
                for (std::size_t n = 0; n < row.size(); ++n)
                    row[n] += (i == j ? 1 : 2) * piece[n];
            }
        for (std::size_t n = 0; n < row.size(); ++n) {
            auto placements = (n + 1) * (n + 2);
            if (row[n] % placements != 0)
                throw std::logic_error("nonintegral conserved word");
            row[n] /= placements;
        }
    }
    for (auto &pair : w.pairs) {
        run(pair.i, pair.j, 1, pair.equal);
        run(pair.i, pair.j, 2, pair.kubo);
    }
}
} // namespace glc::abstract_ht
