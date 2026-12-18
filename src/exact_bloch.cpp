#include "exact.hpp"
#include <bit>
#include <numeric>

namespace glc::exact {
namespace {
struct Flip {
    unsigned left, right;
    Z correction, same, opposite;
    const Z &value(unsigned x) const {
        return bool(x & left) == bool(x & right) ? same : opposite;
    }
};
struct State {
    unsigned mask;
    size_t depth, root;
    Z cost;
};
struct Move {
    size_t i, j;
    const Z *v;
};
using MatrixZ = std::vector<Z>;
using Layers = std::vector<MatrixZ>;

void accumulate(Z &dest, const Z &x, const Z &y, bool subtract = false) {
    if (x == 0 || y == 0)
        return;
    if (subtract)
        mpz_submul(dest.get_mpz_t(), x.get_mpz_t(), y.get_mpz_t());
    else
        mpz_addmul(dest.get_mpz_t(), x.get_mpz_t(), y.get_mpz_t());
}

// dest += sign * left * right, with a possibly rectangular left factor.
void product(MatrixZ &dest, const MatrixZ &left, const MatrixZ &right, size_t m,
             bool subtract = false) {
    for (size_t i = 0; i < std::min(dest.size(), left.size()); ++i) {
        if (left[i] == 0)
            continue;
        for (size_t j = 0; j < m; ++j)
            accumulate(dest[i - i % m + j], left[i], right[(i % m) * m + j], subtract);
    }
}

// W_r = D^r Omega_r in intermediate normalization. Bloch's K_r for r>0
// is stored as a D^(r-1) K_r until the wave recursion has finished.
void solve(const Plan &p, const Z &a, const std::vector<State> &states,
           const std::vector<size_t> &block, const std::vector<Flip> &edges,
           std::vector<int> &index, size_t sites, Poly &out, Stats &stats) {
    const size_t n = p.order;
    size_t m = 0, d = block.size();
    auto state = [&](size_t i) -> const State & { return states[block[i]]; };
    while (m < d && !state(m).depth)
        ++m;
    // Test isolation on the *entire* reachable component before distance pruning.
    Z D = 1;
    for (size_t i = m; i < d; ++i)
        for (size_t j = 0; j < m; ++j) {
            Z diff = state(i).cost - state(j).cost;
            if (diff == 0)
                throw std::runtime_error("one-particle resonance between retained state mask " +
                                         std::to_string(state(j).mask) +
                                         " and external state mask " +
                                         std::to_string(state(i).mask));
            mpz_lcm(D.get_mpz_t(), D.get_mpz_t(), diff.get_mpz_t());
            if (bits(D) > 1048576)
                throw std::runtime_error("one-particle lcm exceeds 1048576 bits");
        }
    // G-I begins at order 2. The denominator of binom(1/2,k)
    // divides 4^k, so one extra factor of two per order suffices.
    D *= 2;
    auto radius = [&](size_t r) { return p.limits.compact_states ? std::min(r, n - r) : r; };
    if (p.limits.compact_states)
        while (state(d - 1).depth > n / 2)
            --d;
    stats.block = std::max(d, stats.block);
    stats.states = std::max(d, stats.states);
    for (size_t i = 0; i < block.size(); ++i)
        index[state(i).mask] = i < d ? int(i) : -1;
    std::vector<Move> moves;
    Z row_bound = 1;
    for (auto &e : edges)
        row_bound += abs(e.same) + abs(e.opposite);
    for (size_t i = 0; i < d; ++i) {
        auto x = state(i).mask;
        for (auto &e : edges) {
            const Z &v = e.value(x);
            if (v == 0)
                continue;
            int j = index[x ^ e.left ^ e.right];
            if (j > int(i)) {
                reserve_workspace(p, stats, 1, 2 * sizeof(Move));
                moves.push_back({i, size_t(j), &v});
            }
        }
    }
    if (moves.empty())
        return;
    size_t width =
        sizeof(Z) + 48 + (bits(a) + n * (bits(D) + bits(row_bound) + bits(Z(m)) + 5) + 7) / 8;
    reserve_workspace(p, stats, m * d + 3 * (n + 1) * m * m, width);
    MatrixZ factor(d * m);
    for (size_t i = m; i < d; ++i)
        for (size_t j = 0; j < m; ++j)
            factor[i * m + j] = D / (state(i).cost - state(j).cost);
    Layers w(n + 1), k(n + 1, MatrixZ(m * m));
    w[0].resize(m * m);
    for (size_t j = 0; j < m; ++j) {
        w[0][j * m + j] = 1;
        k[0][j * m + j] = state(j).cost;
    }
    for (size_t r = 1; r <= n; ++r) {
        size_t rows = d;
        while (state(rows - 1).depth > radius(r))
            --rows;
        reserve_workspace(p, stats, rows * m, width);
        auto &next = w[r];
        next.resize(rows * m);
        auto &prev = w[r - 1];
        auto step = [&](size_t i, size_t j, const Z &v) {
            if (i >= rows || j * m >= prev.size())
                return;
            for (size_t b = 0; b < m; ++b)
                accumulate(next[i * m + b], v, prev[j * m + b]);
        };
        for (auto [i, j, v] : moves) {
            step(i, j, *v);
            step(j, i, *v);
        }
        for (size_t j = 0; j < m * m; ++j)
            std::swap(k[r][j], next[j]);
        if (r == n)
            break;
        for (size_t l = 1; l < r; ++l)
            product(next, w[r - l], k[l], m, true);
        for (size_t i = m * m; i < next.size(); ++i)
            if (next[i] != 0) {
                next[i] *= factor[i];
                next[i] = -next[i];
                stats.integer_bits = std::max(stats.integer_bits, bits(next[i]));
            }
    }
    // S^2 = W^T W; H S = S K. Work coefficient by coefficient,
    // avoiding matrix inversion and any rational inner products.
    Layers s(n + 1, MatrixZ(m * m)), h(n + 1, MatrixZ(m * m));
    bool degenerate = true;
    for (size_t j = 1; j < m; ++j)
        degenerate &= state(j).cost == state(0).cost;
    const bool no_first = std::all_of(k[1].begin(), k[1].end(), [](auto &v) { return v == 0; });
    Z denominator = a;
    for (size_t r = 1; r <= n; ++r) {
        for (auto &v : k[r])
            v *= D;
        if (!degenerate || r + 1 + no_first <= n) {
            for (size_t l = 1; l < r; ++l) {
                auto &u = w[l], &v = w[r - l];
                for (size_t i = m * m; i < std::min(u.size(), v.size()); ++i)
                    if (u[i] != 0)
                        for (size_t j = 0; j < m; ++j)
                            accumulate(s[r][(i % m) * m + j], u[i], v[i - i % m + j]);
                product(s[r], s[l], s[r - l], m, true);
            }
            for (auto &v : s[r]) {
                if (mpz_odd_p(v.get_mpz_t()))
                    throw std::logic_error("nonintegral scaled Bloch metric");
                v >>= 1;
            }
        }
        h[r] = k[r];
        if (!degenerate) {
            product(h[r], s[r], k[0], m);
            product(h[r], k[0], s[r], m, true);
        }
        for (size_t l = 1; l < r; ++l) {
            product(h[r], s[l], k[r - l], m);
            product(h[r], h[r - l], s[l], m, true);
        }
        denominator *= D;
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < m; ++j) {
                const auto &v = h[r][i * m + j];
                if (v != h[r][j * m + i])
                    throw std::logic_error("asymmetric exact Bloch matrix");
                if (v == 0)
                    continue;
                stats.integer_bits = std::max(stats.integer_bits, bits(v));
                auto row = std::countr_zero(state(i).mask), col = std::countr_zero(state(j).mask);
                out[(r * sites + row) * sites + col] = ratio(v, denominator);
            }
    }
}
} // namespace

Poly one_particle(const Plan &p, const std::vector<Site> &sites, const Poly &vacuum, Stats &stats) {
    const size_t count = sites.size();
    Basis basis(p.model, sites, p.limits.max_states);
    Z a = 1;
    for (auto &s : sites)
        include_denominator(a, p.vertices[s.basis].cost);
    for (auto &e : p.edges) {
        include_denominator(a, e.correction);
        for (auto &v : e.flip)
            include_denominator(a, v);
    }
    std::vector<Flip> edges;
    for (size_t i = 0; i < count; ++i)
        for (size_t b = 0; b < p.edges.size(); ++b) {
            auto &bond = p.model.bonds[b];
            if (sites[i].basis != bond.a)
                continue;
            int j = basis.index({sites[i].cell + bond.displacement, bond.b});
            if (j < 0)
                continue;
            auto &e = p.edges[b];
            edges.push_back({1u << i, 1u << j, scaled(e.correction, a), scaled(e.flip[0], a),
                             scaled(e.flip[1], a)});
        }
    reserve_workspace(p, stats, basis.size, sizeof(int));
    reserve_workspace(p, stats, (p.order + 1) * count * count, sizeof(Q) + 64);
    Poly out((p.order + 1) * count * count);
    std::vector<int> index(basis.size, -1);
    std::vector<State> states;
    std::vector<size_t> parent(count);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](size_t i) {
        while (parent[i] != i)
            i = parent[i];
        return i;
    };
    for (size_t i = 0; i < count; ++i) {
        Z cost = scaled(p.vertices[sites[i].basis].cost, a);
        if (cost <= 0)
            throw std::runtime_error("nonpositive one-particle reference cost at site " +
                                     std::to_string(i));
        index[1u << i] = int(i);
        states.push_back({1u << i, 0, i, cost});
    }
    // Simultaneous BFS gives the distance to the nearest retained state.
    // Unite fronts only along nonzero edges, keeping uncoupled sectors separate.
    for (size_t i = 0; i < states.size(); ++i) {
        auto x = states[i].mask;
        for (auto &e : edges) {
            if (e.value(x) == 0)
                continue;
            unsigned y = x ^ e.left ^ e.right;
            if (index[y] >= 0) {
                parent[root(states[i].root)] = root(states[index[y]].root);
                continue;
            }
            Z cost = 0;
            for (unsigned mask = y; mask; mask &= mask - 1)
                cost += states[std::countr_zero(mask)].cost;
            for (auto &f : edges)
                if ((y & f.left) && (y & f.right))
                    cost += f.correction;
            reserve_workspace(p, stats, 1, 2 * sizeof(State) + 64 + bits(cost) / 4);
            index[y] = int(states.size());
            states.push_back({y, states[i].depth + 1, states[i].root, std::move(cost)});
        }
    }
    std::vector<std::vector<size_t>> blocks(count);
    for (size_t i = 0; i < states.size(); ++i)
        blocks[root(states[i].root)].push_back(i);
    auto base = stats.workspace, peak = base;
    for (auto &block : blocks)
        if (!block.empty() && p.order) {
            stats.workspace = base;
            solve(p, a, states, block, edges, index, count, out, stats);
            peak = std::max(peak, stats.workspace);
        }
    stats.workspace = peak;
    for (size_t r = 1; r <= p.order; ++r)
        for (size_t i = 0; i < count; ++i)
            out[(r * count + i) * count + i] -= vacuum[r];
    return out;
}
} // namespace glc::exact
