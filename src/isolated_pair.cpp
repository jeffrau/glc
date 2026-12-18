#include "pair_target.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <sstream>

namespace glc {
namespace pair_detail {
namespace {
using Polynomial = std::vector<Matrix>;
bool same(Real a, Real b) {
    return std::abs(a - b) <= 1e-12L * std::max(std::abs(a), std::abs(b));
}

// Group *all* lower energies in one invariant subspace. No denominators
// internal to that space (or to the complement above the shell) are used.
Polynomial solve(const std::vector<int> &selected, Real energy, const std::vector<Real> &diagonal,
                 const Sparse &v, std::size_t order, const Polynomial &sources,
                 Polynomial &amplitudes, std::size_t dense_budget,
                 const std::vector<int> &distance = {},
                 PairInteraction *history = nullptr) {
    Polynomial h(order + 1, Matrix::Zero(selected.size(), selected.size()));
    if (!sources.empty())
        amplitudes.assign(order + 1, Matrix::Zero(selected.size(), sources[0].cols()));
    if (selected.empty())
        return h;
    PairBasis block;
    block.states[2] = selected;
    partition_sectors(block, diagonal.size(), [&](int i, const auto &edge) {
        for (Sparse::InnerIterator e(v, i); e; ++e)
            if (e.value() != Complex{})
                edge(e.row());
    });
    std::vector<bool> keep(diagonal.size());
    for (int i : selected) {
        if (!same(diagonal.at(i), energy))
            throw std::runtime_error("isolated pair energy inconsistent with frozen reference");
        keep[i] = true;
    }
    for (const auto &part : block.parts) {
        const auto &columns = part.columns[2];
        std::vector<int> here, lower;
        for (int col : columns)
            here.push_back(selected[col]);
        for (int i : part.rows) {
            if (keep[i])
                continue;
            if (same(diagonal[i], energy)) {
                std::ostringstream msg;
                msg << "isolated pair resonance at energy " << energy << " between product states "
                    << here.front() << " and " << i << " outside the selected shell";
                throw std::runtime_error(msg.str());
            }
            if (diagonal[i] < energy)
                lower.push_back(i);
        }
        // In intermediate normalization the lower overlap is the identity.
        // The two off-diagonal overlaps together form a shell-to-shell walk.
        // Its vertices must all lie in the ordinary half-order ball. A
        // one-way probe can enlarge the physical wave but never this ball.
        std::vector<int> ball;
        if (!distance.empty() && !lower.empty()) {
            std::vector<bool> seen(diagonal.size());
            ball = here;
            for (int i : ball)
                seen[i] = true;
            for (std::size_t n = 0, start = 0; n < order / 2 && start < ball.size(); ++n) {
                const auto end = ball.size();
                for (; start < end; ++start)
                    for (Sparse::InnerIterator e(v, ball[start]); e; ++e)
                        if (e.value() != Complex{} && !seen[e.row()]) {
                            seen[e.row()] = true;
                            ball.push_back(e.row());
                        }
            }
            std::erase_if(lower, [&](int i) { return !seen[i]; });
        }
        const auto &lower_domain = ball.empty() ? part.rows : ball;
        // The lower subspace can span almost the entire component. Bound
        // the wave history and square projected series after the reachability
        // test, before finite_sector_frame allocates either dense sequence.
        const long double width = here.size() + lower.size();
        const long double bytes = (order + 1.L) * sizeof(Complex) *
            (8 * width * width + static_cast<long double>(lower.size()) * lower_domain.size());
        if (bytes > dense_budget)
            throw std::length_error(
                "isolated pair projection exceeds max_local_workspace_bytes per worker");
        auto projected = lower;
        projected.insert(projected.end(), here.begin(), here.end());
        if (history) {
            std::size_t rows = here.size();
            for (int i : part.rows) {
                int step = distance.empty() ? 0 : distance[i];
                rows += std::max(0, int(order) + 1 - 2 * step) - (step == 0);
            }
            history->largest_pair_history =
                std::max({history->largest_pair_history, here.size() * rows,
                          lower.size() * (lower.size() + order * lower_domain.size())});
        }
        auto frame =
            finite_sector_frame(diagonal, v, here, projected, order, sources, distance, part.rows);
        Polynomial below;
        if (!lower.empty())
            below = finite_sector_frame(diagonal, v, lower, projected, order, {}, {}, lower_domain)
                        .overlap;
        else
            below.assign(order + 1, Matrix::Zero(here.size(), 0));
        auto local = project(frame, below, lower.size());
        for (std::size_t n = 0; n <= order; ++n)
            for (int i = 0; i < int(here.size()); ++i) {
                for (int j = 0; j < int(here.size()); ++j)
                    h[n](columns[i], columns[j]) = local[n](i, j);
                if (!sources.empty())
                    amplitudes[n].row(columns[i]) = frame.transitions[n].row(i);
            }
    }
    return h;
}
} // namespace

bool Target::matches(Real e) const {
    return same(energy, e);
}

namespace {
// A support with zero weight could still contain a product-state resonance.
// Establish isolation independently of the perturbation on every support
// (including up to two spectators) before allowing any omissions.
bool isolated_binary_shell(const Prepared &p, const std::vector<Real> &gaps,
                           const PairInteraction &bare, Real energy) {
    if (!p.ising || gaps.empty() || p.terms.empty() || bare.order > 20)
        return false;
    const auto &atoms = p.model->atoms;
    for (const auto &a : atoms)
        if (a.twice_spin != 1 || !a.position.allFinite() || (a.position.array() < 0).any() ||
            (a.position.array() >= 1).any())
            return false;
    for (const auto &t : p.terms) {
        if (t.sites.size() != 2)
            return false;
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i)
                if ((i ^ j) != 3 && t.h(i, j) != Complex{})
                    return false;
    }
    // E(A) = sum(gap_i) + sum(U_ij). Drop repulsive links for lower bounds.
    using Links = std::map<Site, Real>;
    std::vector<Links> attractive(atoms.size());
    Real g = *std::min_element(gaps.begin(), gaps.end());
    Real scale = *std::max_element(gaps.begin(), gaps.end());
    Real pair = 2 * g;
    Real separation = 2 * g - energy;
    for (const auto &[key, c] : bare.coefficients) {
        auto [a, b, d] = key.row;
        Real u = c.front().real();
        scale = std::max(scale, std::abs(u));
        Real cost = gaps[a] + gaps[b] + u;
        if (!same(cost, energy))
            separation = std::min(separation, std::abs(cost - energy));
        if (u < 0) {
            attractive[a][{d, b}] = attractive[b][{Cell{} - d, a}] = u;
            pair = std::min(pair, gaps[a] + gaps[b] + u);
        }
    }
    Real margin = 1e-10L * (1 + bare.order) * scale;
    if (!(g > margin && pair > margin && separation > margin))
        return false;
    for (Real e : gaps)
        if (std::abs(e - energy) <= margin)
            return false;
    // The first three sites in lexicographic fractional coordinates have
    // at most one attractive edge, or contain a two-edge star (possibly a
    // triangle). Every later site pays at least its gap plus all attractive
    // links to earlier positions. The ordering commutes with translations.
    Real triple = pair + g, increment = 0;
    for (int i = 0; i < int(atoms.size()); ++i) {
        auto earlier = [&](Site b) {
            for (int k = 0; k < 3; ++k) {
                if (b.cell[k])
                    return b.cell[k] < 0;
                if (atoms[b.basis].position[k] != atoms[i].position[k])
                    return atoms[b.basis].position[k] < atoms[i].position[k];
            }
            return b.basis < i;
        };
        Real bound = gaps[i];
        for (auto [a, u] : attractive[i]) {
            if (earlier(a))
                bound += u;
            for (auto [b, v] : attractive[i]) {
                if (!(a < b))
                    continue;
                const auto &links = attractive[a.basis];
                auto edge = links.find({b.cell - a.cell, b.basis});
                Real w = edge == links.end() ? 0 : edge->second;
                triple = std::min(triple, gaps[i] + gaps[a.basis] + gaps[b.basis] + u + v + w);
            }
        }
        increment = std::min(increment, bound);
    }
    return triple + (2 * bare.order + 2) * increment > energy + margin;
}
} // namespace

bool Target::possible(const Prepared &p, const Cluster &c, std::size_t order, Support mode) const {
    const bool response = mode == Support::DiagonalProbe;
    // Each distinct term must occur once. Further occurrences toggle the
    // parity of both sites. A matrix element ends on at most two shell
    // edges (one for a diagonal probe, zero for the vacuum).
    using Mask = std::uint64_t;
    std::array<Site, 40> sites;
    std::array<Mask, 20> edges;
    int count = 0;
    auto bit = [&](Site s) {
        int i = 0;
        while (i < count && sites[i] != s)
            ++i;
        if (i == count)
            sites[count++] = s;
        return Mask{1} << i;
    };
    Mask odd = 0;
    for (std::size_t k = 0; k < c.size(); ++k) {
        const auto &term = p.terms[c[k].term];
        edges[k] = 0;
        for (Site s : term.sites)
            edges[k] |= bit({s.cell + c[k].origin, s.basis});
        odd ^= edges[k];
    }
    auto matching = [&](auto &&self, Mask mask) -> bool {
        if (!mask)
            return true;
        Site a = sites[std::countr_zero(mask)];
        mask &= mask - 1;
        for (Mask rest = mask; rest; rest &= rest - 1)
            if (contains(a, sites[std::countr_zero(rest)]) && self(self, mask ^ (rest & -rest)))
                return true;
        return false;
    };
    int extra = int(order - c.size());
    int budget = 2 * (extra + (response ? 1 : 2));
    int n = std::popcount(odd);
    if (n > budget)
        return false;
    // Saturation leaves no shared endpoints, even for future extensions.
    if (n == budget && n <= 10)
        return matching(matching, odd);
    if ((mode == Support::Prefix && extra) || extra >= int(c.size()))
        return true;
    auto endpoint = [&](Mask mask) {
        int size = std::popcount(mask);
        if (size > (response ? 2 : 4))
            return false;
        if (matching(matching, mask))
            return true;
        if (response || size != 2)
            return false;
        // Two shell pairs can share an unchanged (even exterior) partner.
        Site a = sites[std::countr_zero(mask)], b = sites[std::countr_zero(mask & (mask - 1))];
        for (auto [i, j, d] : types)
            if ((i == a.basis && contains(b, {a.cell + d, j})) ||
                (j == a.basis && contains(b, {a.cell - d, i})))
                return true;
        return false;
    };
    // For a fixed support only repeats of its own terms are possible.
    // Repeating a term twice does not change parity.
    auto repeats = [&](auto &&self, Mask mask, std::size_t k, int left) -> bool {
        if (endpoint(mask))
            return true;
        if (left)
            for (; k < c.size(); ++k)
                if (self(self, mask ^ edges[k], k + 1, left - 1))
                    return true;
        return false;
    };
    return repeats(repeats, odd, 0, extra);
}

void Target::select(PairResult &result, const std::vector<Real> &gaps, const Prepared &p,
                    const Limits &limits) {
    dense_budget = limits.dense_bytes_per_worker();
    flip_support = limits.selection_rules && isolated_binary_shell(p, gaps, result.pairs, energy);
    // In an infinite periodic system every two sublattices, including
    // identical ones, admit infinitely many separated pairs.
    separation = std::numeric_limits<Real>::infinity();
    bool below = true, above = true;
    for (Real a : gaps)
        for (Real b : gaps) {
            if (same(energy, a + b))
                throw std::invalid_argument("isolated pair overlaps a free-pair energy");
            separation = std::min(separation, std::abs(energy - a - b));
            below &= energy < a + b;
            above &= energy > a + b;
        }
    status = below ? "bound" : above ? "antibound" : "in_gap";
    auto &table = result.pairs.coefficients;
    for (auto it = table.begin(); it != table.end();) {
        auto t = it->first.row;
        Real e = gaps.at(t.a) + gaps.at(t.b) + it->second.front().real();
        if (!matches(e)) {
            it = table.erase(it);
            continue;
        }
        types.insert(t);
        it->second.front() = e;
        ++it;
    }
    if (types.empty())
        throw std::invalid_argument("no isolated pair at the requested bare energy");
    energy = table.begin()->second.front().real();
    if (flip_support)
        for (const auto &t : p.terms)
            if (!contains(t.sites[0], t.sites[1]))
                flip_support = false;
}

FinitePair Target::active(const Basis &basis, const std::vector<Real> &diagonal, const Sparse &v,
                          std::size_t order, const std::vector<Sparse> &probes,
                          PairInteraction &stats) const {
    PairBasis full;
    const int count = basis.sites.size();
    for (int i = 0; i < count; ++i)
        for (int j = i + (basis.dims[i] < 3); j < count; ++j)
            if (contains(basis.sites[i], basis.sites[j])) {
                full.pairs.emplace_back(i, j);
                full.states[2].push_back(basis.strides[i] + basis.strides[j]);
            }
    return active(full, diagonal, v, order, probes, stats);
}

FinitePair Target::active(const PairBasis &basis, const std::vector<Real> &diagonal,
                          const Sparse &v, std::size_t order, const std::vector<Sparse> &probes,
                          PairInteraction &stats) const {
    FinitePair result;
    result.perturbation_norm = v.norm();
    // The ground wave is common to all external occupations. A degenerate
    // product reference would need its own multi-state ground projector.
    if (std::any_of(diagonal.begin() + 1, diagonal.end(), [](Real e) { return !(e > 0); }))
        throw std::runtime_error("isolated pair requires a nondegenerate stable product vacuum");
    auto ground = finite_vacuum_state(diagonal, v, order);
    result.vacuum = Series(order);
    for (std::size_t n = 1; n <= order; ++n) {
        Complex e = (v * ground[n - 1]).eval()[0];
        for (std::size_t k = 1; k < n; ++k)
            e -= result.vacuum.c[k] * ground[n - k][0];
        result.vacuum.c[n] = checked_real(e, "isolated pair vacuum energy");
    }
    Polynomial sources;
    if (!probes.empty()) {
        result.vacuum_transitions.assign(order + 1, Matrix::Zero(1, probes.size()));
        sources.assign(order + 1, Matrix::Zero(diagonal.size(), probes.size()));
        for (std::size_t n = 0; n <= order; ++n) {
            for (int j = 0; j < int(probes.size()); ++j)
                sources[n].col(j) = probes[j] * ground[n];
            for (std::size_t k = 0; k <= n; ++k)
                result.vacuum_transitions[n].noalias() += ground[k].adjoint() * sources[n - k];
        }
    }
    result.pairs = basis.pairs;
    result.interaction = solve(basis.states[2], energy, diagonal, v, order, sources,
                               result.pair_transitions, dense_budget, basis.distance, &stats);
    for (std::size_t n = 0; n <= order; ++n)
        result.interaction[n].diagonal().array() -= result.vacuum.c[n];
    return result;
}

FinitePair Target::exterior(const Basis &basis, const std::vector<Real> &shifted, const Sparse &v,
                            std::size_t order, const std::vector<int> *partners) const {
    std::vector<int> selected;
    if (partners)
        for (int i : *partners)
            selected.push_back(basis.strides[i]);
    else
        selected.push_back(0);
    return exterior(basis.sites.size(), selected, shifted, v, order, partners);
}

FinitePair Target::exterior(int count, const std::vector<int> &selected,
                            const std::vector<Real> &shifted, const Sparse &v, std::size_t order,
                            const std::vector<int> *partners) const {
    FinitePair result;
    Polynomial unused;
    auto h = solve(selected, energy, shifted, v, order, {}, unused, dense_budget);
    if (partners) {
        result.hopping.assign(order + 1, Matrix::Zero(count, count));
        for (std::size_t n = 0; n <= order; ++n)
            for (int i = 0; i < int(selected.size()); ++i)
                for (int j = 0; j < int(selected.size()); ++j)
                    result.hopping[n]((*partners)[i], (*partners)[j]) = h[n](i, j);
    } else {
        result.vacuum = Series(order);
        for (std::size_t n = 0; n <= order; ++n)
            result.vacuum.c[n] = checked_real(h[n](0, 0), "frozen isolated pair");
    }
    return result;
}
} // namespace pair_detail

IsolatedPairResult isolated_pair(const Model &model, const Observable &q,
                                 const Reference &reference, Real energy, std::size_t order,
                                 Limits limits, Progress progress,
                                 const std::vector<Observable> &probes,
                                 const ParticleNumbers &numbers) {
    if (!std::isfinite(energy) || energy <= 0)
        throw std::invalid_argument("isolated pair requires a positive finite bare_energy");
    pair_detail::Target target;
    target.energy = energy;
    auto r = pair_detail::expand(model, q, reference, order, limits, std::move(progress), probes,
                                 numbers, &target);
    r.ground.hopping.clear();
    r.ground.flavors.clear();
    return {std::move(r.ground), std::move(r.pairs), std::move(r.grading),
            target.energy,       target.separation,  target.status};
}
} // namespace glc
