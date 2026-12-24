#pragma once
#include "abstract_graph.hpp"
#include "abstract_thermal.hpp"
#include "thermal_fisher.hpp"
#include <limits>
namespace glc::abstract_ht {
using Wide = __int128_t;
struct Pair {
    int i, j, minimum;
    Row equal, kubo, qfi;
    std::map<int, Row> moments;
};
struct Weight {
    int minimum = 0;
    std::vector<Row> uniform;
    std::vector<Pair> pairs;
    std::size_t states = 0, workspace = 0, children = 0;
    bool words = false;
    Count aut = 1, placements = 0;
    bool plan(const Shape &g, const Request &p) {
        auto cuts = g.bridges();
        minimum = g.e + int(cuts.size());
        // An unmarked once-used leaf vanishes by tracelessness. A
        // single mark can slide past its only exchange under the leaf
        // trace, so all insertion splits agree and cancel. Coincident
        // marks already require a repeated bridge. Count a dimer once.
        bool fisher = p.qfi && g.e && g.e + (g.e == 1 ? 1 : g.leaves()) <= p.order;
        int last = !p.powers.empty()     ? p.total()
                   : (p.equal || fisher) ? p.order
                   : p.kubo              ? p.order - 2
                                         : -1;
        if (last >= g.e)
            for (int i = 0; i < g.v; ++i)
                for (int j = 0; j <= i; ++j) {
                    int low = minimum;
                    for (auto mask : cuts)
                        low -= ((mask >> i) ^ (mask >> j)) & 1;
                    if (low <= last && (!p.powers.empty() || fisher ||
                                        (p.equal && (i != j || !g.e || p.coincident)) ||
                                        (p.kubo && low <= p.order - 2))) {
                        auto &q = pairs.emplace_back(Pair{i, j, low, {}, {}, {}, {}});
                        if (fisher && low <= p.order)
                            q.qfi.resize(p.order + 1);
                        for (int k : p.powers)
                            if (low <= p.order + k)
                                q.moments[k].resize(p.order + 1);
                        if (p.equal && low <= p.order && (i != j || !g.e || p.coincident))
                            q.equal.resize(p.order + 1);
                        if (p.kubo && low <= p.order - 2)
                            q.kubo.resize(p.order - 1);
                    }
                }
        if (minimum <= p.order || !pairs.empty() ||
            (p.field && g.e + 2 <= p.order && g.leaves() <= p.order - g.e)) {
            uniform.resize(p.field + 1);
            for (int k = 0; k <= p.field; k += 2)
                uniform[k].resize(p.order - k + 1);
            return true;
        }
        return false;
    }
};
inline Integer scale_trace(Wide w, int n, int dimension, int spin) {
    Integer x = w;
    if (spin >= 2)
        for (int j = 0; j < n; ++j)
            x *= spin + 1;
    if (x % dimension != 0)
        throw std::logic_error("nonintegral scaled graph moment");
    return x / dimension;
}
// Energy and uniform magnetic cumulants use commuting insertions. Differentiate
// Z'=Z (log Z)' before connected-subgraph subtraction. The two marked series
// have one combined insertion or two separate insertions, respectively.
inline void connected(Weight &w, int order, int field) {
    auto raw = w.uniform;
    for (int n = 0; n <= order; ++n)
        for (int k = 0; k <= std::min(field, order - n); k += 2) {
            Integer &x = w.uniform[k][n];
            if (n + k == 0) {
                x = 0;
                continue;
            }
            for (int j = n ? 1 : 0; j <= n; ++j)
                for (int l = 0; l <= k; l += 2) {
                    if ((!n && !l) || (j == n && l == k))
                        continue;
                    auto c = n ? choose(n - 1, j - 1) * choose(k, l) : choose(k - 1, l - 1);
                    x -= c * w.uniform[l][j] * raw[k - l][n - j];
                }
        }
    for (auto &q : w.pairs) {
        auto normalize = [&](Row &row, int marks) {
            for (int n = 1; n < int(row.size()); ++n)
                for (int j = 1; j <= n; ++j)
                    row[n] -= choose(n + marks, j) * raw[0][j] * row[n - j];
        };
        normalize(q.equal, 1);
        normalize(q.kubo, 2);
        normalize(q.qfi, 1);
        for (auto &[k, row] : q.moments)
            normalize(row, 1);
    }
}

struct Hop {
    int target, value;
};
struct LadderHop {
    int target;
    std::int64_t value, transpose;
};
struct BasisState {
    std::array<signed char, capacity> z{};
    int total = 0;
};
// Stream columns in fixed magnetization sectors. For equal-time insertions
// only diagonal moments are needed. For the Kubo integral retain all ordered
// splits between insertions, including both ends and degenerate energies.
template <class Power, bool Ladder>
void columns(const Shape &g, const Request &p, Weight &w, int spin, int order, int size) {
    int r = -1;
    Map wanted{};
    for (auto &q : w.pairs)
        if (!q.kubo.empty()) {
            r = p.order - 2;
            wanted[q.j] = 1;
        }
    std::vector<int> select;
    for (int j = 0; j < g.v; ++j)
        if (wanted[j])
            select.push_back(j);
    using Moments = std::array<Wide, capacity>;
    std::vector<Moments> equal(w.pairs.size()), kubo(w.pairs.size());
    // Sum each split before applying its potentially large weight.
    // The weighted sum uses arbitrary precision even in a floating request.
    bool qfi = std::any_of(w.pairs.begin(), w.pairs.end(), [](auto &q) { return !q.qfi.empty(); });
    if (qfi || !p.powers.empty())
        r = p.total();
    struct Split {
        int a, b;
    };
    std::vector<Split> splits;
    if (qfi)
        for (int n = 2; n <= p.order; ++n)
            for (int a = 0; 2 * a <= n; ++a)
                if (fisher::weights[n][a])
                    splits.push_back({a, n - a});
    std::vector<Wide> fisher_trace(splits.size() * w.pairs.size());
    std::vector<std::vector<Moments>> dynamic(p.powers.size(),
                                              std::vector<Moments>(w.pairs.size()));
    Moments magnetic[capacity]{};
    std::vector<BasisState> states(size);
    std::vector<int> ids(size);
    // A cyclic spin-axis permutation places both marks along z.
    // If pair flips are present, parity replaces total magnetization.
    bool conserve = true;
    for (int k = 0; k < g.e; ++k) {
        auto c = p.exchange[g.edges[k].color];
        conserve &= c[0] == c[1];
    }
    int end = conserve ? spin * g.v : 1;
    std::vector<std::vector<int>> sectors(end + 1);
    Map stride{};
    int d = spin + 1;
    for (int u = 0; u < size; ++u) {
        int n = 0, m = 1;
        for (int j = 0; j < g.v; ++j, m *= d) {
            int digit = (u / m) % d;
            stride[j] = m;
            n += digit;
            states[u].z[j] = spin == 2 ? 1 - digit : spin - 2 * digit;
            states[u].total += states[u].z[j];
        }
        if (!conserve)
            n &= 1;
        ids[u] = int(sectors[n].size());
        sectors[n].push_back(u);
    }
    for (int sector = 0; sector <= end; ++sector) {
        auto &codes = sectors[sector];
        int width = int(codes.size());
        std::vector<std::size_t> offset{0};
        std::vector<std::conditional_t<Ladder, std::int64_t, int>> diagonal(width);
        std::vector<std::conditional_t<Ladder, LadderHop, Hop>> hops;
        for (int a = 0; a < width; ++a) {
            int u = codes[a];
            auto &z = states[u].z;
            for (int k = 0; k < g.e; ++k) {
                auto [i, j, t] = g.edges[k];
                auto [x, y, dz] = p.exchange[t];
                if constexpr (Ladder) {
                    // A diagonal similarity makes both ladder operators integral:
                    // |t> goes to |t+1> with 2S-t and to |t-1> with t.
                    // Build both orientations of -4H. Diagonal marks commute
                    // with this basis change, including inside split traces.
                    diagonal[a] -= std::int64_t(dz) * z[i] * z[j];
                    auto flip = [&](int di, int dj, std::int64_t coefficient) {
                        const int l = (spin + di * z[i]) / 2, r = (spin + dj * z[j]) / 2;
                        if (l && r && coefficient)
                            hops.push_back({ids[u + di * stride[i] + dj * stride[j]],
                                            coefficient * l * r,
                                            coefficient * (spin - l + 1) * (spin - r + 1)});
                    };
                    for (int sign : {-1, 1}) {
                        flip(sign, sign, -(x - y));
                        flip(sign, -sign, -(x + y));
                    }
                } else {
                    int c = -(x + y) / spin, pair = -(x - y) / spin;
                    diagonal[a] -= dz * z[i] * z[j];
                    if (pair && z[i] > -1 && z[j] > -1)
                        hops.push_back({ids[u + stride[i] + stride[j]], pair});
                    if (pair && z[i] < 1 && z[j] < 1)
                        hops.push_back({ids[u - stride[i] - stride[j]], pair});
                    if (z[i] > -1 && z[j] < 1)
                        hops.push_back({ids[u + stride[i] - stride[j]], c});
                    if (z[i] < 1 && z[j] > -1)
                        hops.push_back({ids[u - stride[i] + stride[j]], c});
                }
            }
            offset.push_back(hops.size());
        }
        int depth = std::max((order + 1) / 2, r);
        std::vector<Power> mem(std::size_t(width) * (r < 0 ? 2 : depth + 1));
        auto col = [&](int n) { return mem.data() + std::size_t(width) * (r < 0 ? n % 2 : n); };
        std::vector<Power> dual(Ladder ? mem.size() : 0);
        auto row = [&](int n) {
            if constexpr (Ladder)
                return dual.data() + (col(n) - mem.data());
            return col(n);
        };
        for (int seed = 0; seed < width; ++seed) {
            int u = codes[seed];
            if (u > size - 1 - u)
                continue;
            const int copies = u == size - 1 - u ? 1 : 2;
            auto &initial = states[u];
            std::fill_n(col(0), width, 0);
            col(0)[seed] = 1;
            if constexpr (Ladder) {
                std::fill_n(row(0), width, 0);
                row(0)[seed] = 1;
            }
            Moments moment{};
            moment[0] = 1;
            for (int k = 1; k <= depth; ++k) {
                auto a = col(k - 1), b = col(k);
                Wide odd = 0, even = 0;
                for (int x = 0; x < width; ++x) {
                    Power y = a[x] * diagonal[x];
                    Power other = 0;
                    if constexpr (Ladder)
                        other = row(k - 1)[x] * diagonal[x];
                    for (auto h = offset[x]; h < offset[x + 1]; ++h) {
                        y += a[hops[h].target] * hops[h].value;
                        if constexpr (Ladder)
                            other += row(k - 1)[hops[h].target] * hops[h].transpose;
                    }
                    if constexpr (Ladder)
                        row(k)[x] = other;
                    b[x] = y;
                    if (2 * k - 1 <= order) {
                        odd += Wide(y) * row(k - 1)[x];
                        if (2 * k <= order)
                            even += Wide(y) * row(k)[x];
                    }
                }
                if (2 * k - 1 <= order)
                    moment[2 * k - 1] = odd;
                if (2 * k <= order)
                    moment[2 * k] = even;
            }
            for (int k = 0; k <= order; ++k) {
                Wide z = moment[k] * copies;
                for (int t = 0; t <= std::min(p.field, order - k); t += 2) {
                    if (t)
                        z *= initial.total * initial.total;
                    magnetic[t][k] += z;
                }
            }
            Moments split[capacity]{};
            for (int x = 0; x < width && !select.empty(); ++x) {
                auto &target = states[codes[x]];
                for (int k = 0; k <= p.order - 2; ++k) {
                    Wide v = 0;
                    for (int a = 0; a * 2 <= k; ++a)
                        v += Wide(row(a)[x]) * col(k - a)[x] * (2 * a == k ? 1 : 2);
                    if (!v)
                        continue;
                    for (int j : select)
                        split[j][k] += v * target.z[j];
                }
            }
            for (std::size_t h = 0; h < splits.size(); ++h) {
                auto [a, b] = splits[h];
                Moments marked{};
                for (int x = 0; x < width; ++x) {
                    Wide v = Wide(row(a)[x]) * col(b)[x];
                    if (!v)
                        continue;
                    auto &target = states[codes[x]];
                    for (int j = 0; j < g.v; ++j)
                        marked[j] += v * target.z[j];
                }
                for (std::size_t t = 0; t < w.pairs.size(); ++t) {
                    auto &q = w.pairs[t];
                    if (!q.qfi.empty())
                        fisher_trace[h * w.pairs.size() + t] +=
                            marked[q.j] * (copies * initial.z[q.i]);
                }
            }
            // P = -H in integer units. Expand Tr(P^n Z_i ad_H^k(Z_j))
            // with k insertions shared between the two propagators. Diagonal
            // similarity preserves symmetry under interchange of the legs.
            for (std::size_t h = 0; h < p.powers.size(); ++h) {
                int k = p.powers[h];
                Moments marked[capacity]{};
                std::array<std::int64_t, capacity> coeff{};
                for (int a = 0; a <= k; ++a)
                    coeff[a] = (a % 2 ? -1 : 1) * choose(k, a);
                for (int n = 0; n <= order; ++n) {
                    for (int x = 0; x < width; ++x) {
                        Wide v = 0;
                        for (int a = 0; a <= k; ++a)
                            v += Wide(coeff[a]) * row(a)[x] * col(n + k - a)[x];
                        if (!v)
                            continue;
                        auto &target = states[codes[x]];
                        for (int j = 0; j < g.v; ++j)
                            marked[j][n] += v * target.z[j];
                    }
                }
                for (std::size_t t = 0; t < w.pairs.size(); ++t) {
                    auto &q = w.pairs[t];
                    int f = copies * initial.z[q.i];
                    for (int n = 0; n <= order; ++n)
                        dynamic[h][t][n] += marked[q.j][n] * f;
                }
            }
            for (std::size_t t = 0; t < w.pairs.size(); ++t) {
                auto &q = w.pairs[t];
                int f = copies * initial.z[q.i];
                for (int k = 0; k < int(q.equal.size()); ++k)
                    equal[t][k] += moment[k] * (f * initial.z[q.j]);
                for (int k = 0; k < int(q.kubo.size()); ++k)
                    kubo[t][k] += split[q.j][k] * f;
            }
        }
    }
    for (int k = 0; k <= p.field; k += 2)
        for (int n = 0; n <= order - k; ++n)
            w.uniform[k][n] = scale_trace(magnetic[k][n], n + k, size, spin);
    for (std::size_t t = 0; t < w.pairs.size(); ++t) {
        auto &q = w.pairs[t];
        if (!q.qfi.empty())
            for (std::size_t h = 0; h < splits.size(); ++h) {
                auto [a, b] = splits[h];
                int n = a + b;
                auto value = scale_trace(fisher_trace[h * w.pairs.size() + t], n + 1, size, spin);
                q.qfi[n] += value * fisher::weights[n][a] * (n + 1) * (a == b ? 1 : 2);
            }
        for (int n = 0; n < int(q.equal.size()); ++n)
            q.equal[n] = (n + 1) * scale_trace(equal[t][n], n + 1, size, spin);
        for (int n = 0; n < int(q.kubo.size()); ++n)
            q.kubo[n] = (n + 2) * scale_trace(kubo[t][n], n + 2, size, spin);
        for (std::size_t h = 0; h < p.powers.size(); ++h) {
            int k = p.powers[h];
            if (auto it = q.moments.find(k); it != q.moments.end())
                for (int n = 0; n <= order; ++n)
                    it->second[n] = (n + 1) * scale_trace(dynamic[h][t][n], n + k + 1, size, spin);
        }
    }
    connected(w, order, p.field);
}

inline void sector_trace(const Shape &g, const Request &p, Weight &w, int spin) {
    int size = 1;
    for (int i = 0; i < g.v; ++i) {
        if (size > INT_MAX / (spin + 1))
            throw std::length_error("abstract product space too large");
        size *= spin + 1;
    }
    w.states = size;
    if (p.limits.max_states && w.states > *p.limits.max_states)
        throw std::length_error("abstract graph exceeds max_states");
    int n = p.order;
    if (w.minimum > n && !p.qfi && !p.equal && !p.field && p.powers.empty())
        n -= 2;
    int depth = std::max((n + 1) / 2, p.kubo ? p.order - 2 : 0);
    if (p.qfi || !p.powers.empty())
        depth = p.total();
    Integer radius = 0;
    for (int k = 0; k < g.e; ++k) {
        auto [x, y, z] = p.exchange[g.edges[k].color];
        if (spin <= 2) {
            radius += std::abs(z) + std::abs(x + y) + std::abs(x - y);
            continue;
        }
        // Bound both orientations of the rescaled ladder matrix. Maximize
        // per bond, retaining the exact zeros at the ends of the ladders.
        std::int64_t largest = 0;
        for (int i = 0; i <= spin; ++i)
            for (int j = 0; j <= spin; ++j) {
                auto diagonal =
                    std::int64_t(std::abs(z)) * std::abs((spin - 2 * i) * (spin - 2 * j));
                auto forward = diagonal, backward = diagonal;
                auto add = [&](int a, int b, std::int64_t value) {
                    if (a && b) {
                        forward += value * a * b;
                        backward += value * (spin - a + 1) * (spin - b + 1);
                    }
                };
                add(i, j, std::abs(x - y));
                add(spin - i, spin - j, std::abs(x - y));
                add(i, spin - j, std::abs(x + y));
                add(spin - i, j, std::abs(x + y));
                largest = std::max({largest, forward, backward});
            }
        radius += largest;
    }
    const int mark = spin > 2 ? spin : 1;
    auto bound = [&](int k) {
        Integer x = 1;
        for (int j = 0; j < k; ++j)
            x *= radius;
        return x;
    };
    // Absolute row sums bound every partial sum of the trace and of the
    // insertion convolution, even before summing inversion partners.
    for (int k = 0; k <= p.field; k += 2) {
        Integer x = bound(n - k) * size * (n + 2) * mark * mark;
        for (int i = 0; i < k; ++i)
            x *= g.v * mark;
        if (x >= (Integer(1) << 126))
            throw std::overflow_error("abstract trace exceeds 128-bit bound");
    }
    w.workspace = w.states * (160 + 64 * g.e + 16 * (depth + 1)) + 65536;
    if (spin > 2)
        w.workspace += w.states * (160 * g.e + 16 * (depth + 1));
    if (!p.powers.empty()) {
        if ((bound(p.total()) * size * mark * mark << p.powers.back()) >= (Integer(1) << 126))
            throw std::overflow_error("abstract frequency moment exceeds 128-bit bound");
        w.workspace += p.powers.size() * (64 + w.pairs.size() * capacity * sizeof(Wide));
    }
    if (p.qfi)
        w.workspace += (n + 1) * (n + 1) * (sizeof(Wide) * w.pairs.size() + 2 * sizeof(int));
    if (w.workspace > p.limits.dense_bytes_per_worker())
        throw std::length_error("abstract trace exceeds max_local_workspace_bytes");
    auto run = [&]<bool Ladder>() {
        if (bound(depth) < (Integer(1) << 62))
            columns<std::int64_t, Ladder>(g, p, w, spin, n, size);
        else
            columns<Wide, Ladder>(g, p, w, spin, n, size);
    };
    if (spin > 2)
        run.template operator()<true>();
    else
        run.template operator()<false>();
}
} // namespace glc::abstract_ht
