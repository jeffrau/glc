#include "exact.hpp"
#include "glc/timing.hpp"
#include "ground_orders.hpp"
#include <bit>
#include <numeric>
#include <type_traits>
namespace glc::exact {
namespace {
struct BondFlip {
    unsigned left, right;
    const Edge *data;
    int parity(unsigned state) const {
        return bool(state & left) != bool(state & right);
    }
};
struct State {
    unsigned mask;
    size_t depth;
    Q cost, probe;
};
struct Transition {
    size_t from, to;
    Q v, q;
};

// Direct fractions and denominator-cleared integers use the same order loop.
// Costs are positive throughout the full vacuum sector before any restriction.
template <class T>
Weight recurrence(const Plan &p, const std::vector<State> &states,
                  const std::vector<Transition> &moves, Stats &stats) {
    constexpr bool integer = std::is_same_v<T, Z>;
    const auto n = p.order, d = states.size();
    Z a = 1, b = 1, D = 1;
    for (auto &s : states) {
        include_denominator(a, s.cost);
        include_denominator(b, s.probe);
    }
    for (auto &m : moves) {
        include_denominator(a, m.v);
        include_denominator(b, m.q);
    }
    for (size_t i = 1; i < d; ++i) {
        Z delta = scaled(states[i].cost, a);
        mpz_lcm(D.get_mpz_t(), D.get_mpz_t(), delta.get_mpz_t());
        if (bits(D) > 1048576)
            throw std::runtime_error("excitation lcm exceeds 1048576 bits");
    }
    struct Step {
        size_t i, j;
        T v, q;
    };
    auto convert = [](const Q &v, const Z &scale) -> T {
        if constexpr (integer)
            return scaled(v, scale);
        else
            return v;
    };
    std::vector<Step> steps;
    std::vector<T> factors(d), probe(d);
    Z max_v = 0, max_factor = 1;
    for (auto &m : moves) {
        Z v = abs(scaled(m.v, a));
        if (v > max_v)
            max_v = v;
        steps.push_back({m.from, m.to, convert(m.v, a), convert(m.q, b)});
    }
    for (size_t i = 1; i < d; ++i) {
        Z f = D / scaled(states[i].cost, a);
        if (f > max_factor)
            max_factor = f;
        if constexpr (integer)
            factors[i] = f;
        else
            factors[i] = 1 / states[i].cost;
        probe[i] = convert(states[i].probe, b);
    }
    // Bound each order-r integer vector by (4 * max row sum * max factor)^r.
    const auto growth = bits(4 * max_factor * max_v * std::max<size_t>(1, moves.size()));
    auto width = (growth * n + bits(D) * n + bits(a) + bits(b) + 127) / 8;
    reserve_workspace(p, stats, d * (n + 2), sizeof(T) + 32 + width * (integer ? 1 : 2));
    std::vector<std::vector<T>> w(n + 1, std::vector<T>(d));
    std::vector<T> e(n + 1), norm(n + 1), obs(n + 1), y(d);
    using Vector = std::vector<T>;
    ground_orders(
        w, e,
        [&](const Vector &x) -> Vector & {
            std::fill(y.begin(), y.end(), 0);
            for (auto &m : steps)
                if (m.v != 0) {
                    if (x[m.i] != 0)
                        y[m.j] += m.v * x[m.i];
                    if (x[m.j] != 0)
                        y[m.i] += m.v * x[m.j];
                }
            return y;
        },
        [](const T &v) { return v; },
        [](Vector &rhs, const T &k, const Vector &x) {
            if (k != 0)
                for (size_t i = 1; i < x.size(); ++i)
                    if (x[i] != 0)
                        rhs[i] -= k * x[i];
        },
        [&](size_t r, const Vector &rhs, Vector &next) {
            for (size_t i = 1; i < d; ++i) {
                if (states[i].depth > r ||
                    (p.limits.compact_states && !p.transverse && states[i].depth > n - r))
                    continue;
                next[i] = -rhs[i] * factors[i];
                if constexpr (integer)
                    stats.integer_bits = std::max(stats.integer_bits, bits(next[i]));
            }
        });
    Weight out(n);
    Z scale = 1;
    for (size_t r = 1; r <= n; ++r) {
        if (p.source) {
            for (size_t i = 1; i < d; ++i) {
                T product = 0;
                for (size_t k = states[i].depth; k + states[i].depth <= r; ++k)
                    product += w[k][i] * w[r - k][i];
                norm[r] += product;
                obs[r] += product * probe[i];
            }
            for (auto &m : steps)
                if (m.q != 0) {
                    T product = 0;
                    for (size_t k = states[m.i].depth; k + states[m.j].depth <= r; ++k)
                        product += w[k][m.i] * w[r - k][m.j];
                    obs[r] += 2 * product * m.q;
                }
            for (size_t k = 1; k < r; ++k)
                obs[r] -= norm[k] * obs[r - k];
        }
        if constexpr (integer) {
            out.c[0][r] = ratio(e[r], a * scale);
            scale *= D;
            out.c[1][r] = ratio(obs[r], b * scale);
        } else {
            out.c[0][r] = e[r];
            out.c[1][r] = obs[r];
        }
    }
    return out;
}
} // namespace

Weight ground(const Plan &p, const std::vector<Site> &sites, Stats &stats) {
    Basis basis(p.model, sites, p.limits.max_states);
    std::vector<BondFlip> edges;
    for (size_t i = 0; i < sites.size(); ++i)
        for (size_t k = 0; k < p.edges.size(); ++k) {
            const Bond &bond = p.model.bonds[k];
            if (sites[i].basis != bond.a)
                continue;
            int j = basis.index({sites[i].cell + bond.displacement, bond.b});
            if (j >= 0)
                edges.push_back({1u << i, 1u << j, &p.edges[k]});
        }
    reserve_workspace(p, stats, basis.size, sizeof(int));
    std::vector<int> index(basis.size, -1);
    std::vector<State> states;
    index[0] = 0;
    states.push_back({0, 0, 0, 0});
    // Traverse all nonzero V transitions even for a compact work vector.
    for (size_t i = 0; i < states.size(); ++i) {
        unsigned x = states[i].mask;
        for (auto &e : edges)
            if (e.data->flip[e.parity(x)] != 0) {
                unsigned y = x ^ e.left ^ e.right;
                if (index[y] >= 0)
                    continue;
                Q cost = 0, probe = 0;
                for (unsigned mask = y; mask; mask &= mask - 1) {
                    auto &v = p.vertices[sites[std::countr_zero(mask)].basis];
                    cost += v.cost;
                    probe += v.probe;
                }
                for (auto &f : edges)
                    if ((y & f.left) && (y & f.right)) {
                        cost += f.data->correction;
                        probe += f.data->probe;
                    }
                if (cost <= 0) {
                    std::string label;
                    for (auto s : sites)
                        label += " " + std::to_string(s.basis) + "@(" + std::to_string(s.cell[0]) +
                                 "," + std::to_string(s.cell[1]) + "," + std::to_string(s.cell[2]) +
                                 ")";
                    throw std::runtime_error(
                        std::string(cost == 0 ? "zero energy denominator" : "unstable reference") +
                        " on" + label + ", state mask " + std::to_string(y) + ", cost " +
                        cost.get_str());
                }
                reserve_workspace(p, stats, 1, 2 * sizeof(State) + 128);
                index[y] = int(states.size());
                states.push_back({y, states[i].depth + 1, std::move(cost), std::move(probe)});
            }
    }
    if (p.limits.compact_states && !p.transverse)
        while (states.back().depth > p.order / 2)
            states.pop_back();
    stats.states = states.size();
    if (states.size() == 1)
        return Weight(p.order);
    std::vector<Transition> transitions;
    for (size_t i = 0; i < states.size(); ++i) {
        unsigned x = states[i].mask;
        for (auto &e : edges) {
            int j = index[x ^ e.left ^ e.right];
            if (j <= int(i) || size_t(j) >= states.size())
                continue;
            auto parity = e.parity(x);
            auto &v = e.data->flip[parity], &q = e.data->insert[parity];
            if (v == 0 && q == 0)
                continue;
            reserve_workspace(p, stats, 1, 2 * sizeof(Transition) + 192);
            transitions.push_back({i, size_t(j), v, q});
        }
    }
    return p.direct ? recurrence<Q>(p, states, transitions, stats)
                    : recurrence<Z>(p, states, transitions, stats);
}
} // namespace glc::exact
