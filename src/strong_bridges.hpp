#pragma once
#include "strong_crossings.hpp"
#include <bit>

namespace glc::strong {
// Used only on graphs of two-site interactions.
inline std::pair<int, unsigned> bridge(const Events &e) {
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

// A singly used separating edge contributes exactly
//   -beta sum_i c_i Tr(A_i exp(-beta H_L)) Tr(B_i exp(-beta H_R)).
// This identity is for the raw trace, at arbitrary remaining couplings
// and uniform source. Each further split leaves two new endpoint marks.
// Every non-root trace omits ONE cyclic -beta, whatever its mark count.
// Thus internal joins just multiply. Only the root restores -beta.
// The two beta derivatives remain well defined even at beta = 0.
template <class Engine> class BridgePlan {
    Engine &engine;
    struct Channel {
        int left, right;
        Real coefficient;
    };
    struct Cut {
        unsigned side = 0;
        std::vector<Channel> channels;
    };
    std::vector<Cut> cuts;
    std::map<std::vector<int>, Grid> cache;
    int edges;
    unsigned all;

    // A cut of the whole support remains a cut when earlier splits
    // restrict us to a connected fragment. Prefer balanced traces.
    int choose(const Events &e, unsigned sites) const {
        int marks = 0, size = 0;
        for (auto x : e) {
            marks += x.id >= edges;
            size += x.count;
        }
        // Bound the number of independent endpoint indices. With a
        // conserved source we can move the charge past all events but
        // one. Two separate marks need not commute with that charge.
        if (marks >= 2 || (marks && engine.p.conserved))
            return -1;
        int chosen = -1, cost = INT_MAX;
        for (auto x : e) {
            if (x.id >= edges || x.count != 1 || !cuts[x.id].side)
                continue;
            unsigned side = cuts[x.id].side & sites;
            int n = 0;
            for (auto y : e)
                if (y.id != x.id && (side & (1u << y.u)))
                    n += y.count;
            int score = std::max(n, size - 1 - n);
            if (score < cost) {
                chosen = x.id;
                cost = score;
            }
        }
        return chosen;
    }

    const Grid &fragment(const Events &e, unsigned sites, int derivatives) {
        std::vector<int> key{int(sites), derivatives};
        for (auto x : e)
            key.push_back(x.id * 16 + x.count);
        auto [it, fresh] = cache.try_emplace(key);
        if (!fresh) {
            ++engine.stats.hits;
            return it->second;
        }
        engine.reserve(256 + sizeof(int) * key.size() + sizeof(Jet) * engine.nt);
        int i = choose(e, sites);
        it->second =
            i < 0 ? engine.fragment(e, sites, derivatives) : join(e, sites, i, derivatives);
        return it->second;
    }

    Grid join(const Events &e, unsigned sites, int i, int derivatives) {
        ++engine.stats.splits;
        auto &cut = cuts[i];
        auto [u, v, term] = engine.g.edges[i];
        unsigned left = cut.side & sites, right = sites ^ left;
        Events l, r;
        for (auto x : e)
            if (x.id != i)
                ((left & (1u << x.u)) ? l : r).push_back(x);
        l.push_back({u, -1, 0, 1});
        r.push_back({v, -1, 0, 1});
        // Trace the smaller side first. A component that starts in a
        // positive source power only needs the complementary derivative
        // on its partner. Use exact zeros of the actual trace grid.
        bool reverse = l.size() > r.size();
        if (reverse) {
            std::swap(l, r);
            std::swap(left, right);
        }
        std::vector<Sum> sum(engine.nt);
        for (auto channel : cut.channels) {
            if (reverse)
                std::swap(channel.left, channel.right);
            l.back().id = channel.left;
            r.back().id = channel.right;
            const auto &a = fragment(l, left, derivatives);
            int need = -1;
            for (auto x : a) {
                if (x.v != 0) {
                    need = derivatives;
                    break;
                }
                if (x.b != 0 || x.bb != 0 || (derivatives >= 2 && x.ss != 0))
                    need = std::max(need, 0);
                if (derivatives && x.s != 0)
                    need = std::max(need, derivatives - 1);
            }
            if (need < 0)
                continue;
            const auto &b = fragment(r, right, need);
            for (int t = 0; t < engine.nt; ++t)
                sum[t].add(a[t] * b[t] * channel.coefficient);
        }
        Grid result(engine.nt);
        for (int t = 0; t < engine.nt; ++t)
            result[t] = sum[t].get();
        return result;
    }

  public:
    explicit BridgePlan(Engine &solver, bool *attempted)
        : engine(solver), edges(solver.g.edges.size()), all((1u << solver.g.basis.size()) - 1) {
        if (!attempted || edges < 2)
            return;
        // No tests on Hamiltonian names or spectral degeneracies. A
        // one-site perturbation stays on its side and never joins sites.
        cuts.resize(edges);
        for (int i = 0; i < edges; ++i) {
            auto x = solver.g.edges[i];
            if (x.v < 0)
                continue;
            unsigned left = 1u << x.u, before;
            do {
                before = left;
                for (int j = 0; j < edges; ++j) {
                    auto y = solver.g.edges[j];
                    if (j == i || y.v < 0)
                        continue;
                    unsigned pair = (1u << y.u) | (1u << y.v);
                    if (left & pair)
                        left |= pair;
                }
            } while (before != left);
            if (left & (1u << x.v))
                continue;
            *attempted = true;
            auto &cut = cuts[i];
            solver.endpoints(i, std::popcount(left) > std::popcount(all ^ left),
                             [&](int a, int b, Real c) {
                                 solver.reserve(2 * sizeof(Channel));
                                 cut.channels.push_back({a, b, c});
                             });
            if (!cut.channels.empty())
                cut.side = left;
        }
        if (std::none_of(cuts.begin(), cuts.end(), [](auto &c) { return c.side; }))
            cuts.clear();
        else
            solver.reserve((edges + 1) * (2048 + sizeof(Jet) * 4 * solver.nt));
    }

    bool evaluate(const Events &e, Grid &out) {
        if (cuts.empty())
            return false;
        int i = choose(e, all);
        if (i < 0)
            return false;
        ++engine.stats.factored;
        out = join(e, all, i, engine.p.r.source ? 2 : 0);
        for (int t = 0; t < engine.nt; ++t)
            out[t] = out[t] * Jet{-engine.p.r.betas[t], -1};
        return true;
    }
};

// Extra fragment tables are optional. Destroy them before retrying the
// same support with the original worker allowance and direct contraction.
template <class Engine>
std::vector<Grid> trace_support(const Problem &p, const Support &g, Stats &s) {
    if ((p.r.limits.thermal_bridge_responses || p.r.two_cuts != Mode::Off) && g.edges.size() >= 2) {
        bool attempted = false;
        try {
            return Engine(p, g, s).run(&attempted);
        } catch (const std::length_error &) {
            if (!attempted || p.r.two_cuts == Mode::Force)
                throw;
            Stats retry;
            retry.memory = s.memory;
            retry.dimension = s.dimension;
            retry.retries = s.retries;
            retry.bridge_retries = 1;
            s = retry;
        }
    }
    return Engine(p, g, s).run(nullptr);
}
} // namespace glc::strong
