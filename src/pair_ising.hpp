#pragma once
#include "coupled.hpp"
#include "glc/pairs.hpp"
#include "glc/timing.hpp"
#include "inventory_budget.hpp"
#include "ising_boundary_cache.hpp"
#include "pair_jobs.hpp"
#include "pair_target.hpp"
#include "reference_diagonal.hpp"
#include <algorithm>
#include <sstream>

namespace glc::pair_detail {
// Coefficients of a finite perturbation set after summing over the
// absolute translation. Relative displacements and both pair anchors
// are retained. See docs/ising-pairs.md for the boundary differences.
class IsingWeights {
    const Prepared &p;
    const Model &model;
    const Limits &limits;
    PairResult &out;
    const Target *target;
    const std::size_t order;
    using Hops = decltype(GroundResult::hopping);
    using Interactions = decltype(PairInteraction::coefficients);
    struct Weight {
        Series vacuum;
        Hops h;
        Interactions w;
        std::optional<CoupledKernels> joint;
    };
    std::map<Cluster, Weight> previous;

    // The active label fixes the ordered local bases, all internal H0
    // bonds and the actual perturbation. Decorate it with the occupied
    // exterior links. Keep individual diagonal matrices, including their
    // orientation and multiplicity, rather than rounded sums of fields.
    struct Link {
        int active, bond;
        bool reversed;
    };
    std::optional<spin_graph::Model> graphs;
    IsingBoundaryCache cache;
    // Per local term, the vacuum and the complete grade-one subspace
    // must each be invariant. A probe is never part of this test.
    std::vector<bool> closed;

    Real interaction(int id, int a, int b) const {
        const auto &h = p.bond_h[id];
        int j = b * (model.atoms[model.bonds[id].a].twice_spin + 1);
        return checked_real((h(a + j, a + j) - h(j, j)) - (h(a, a) - h(0, 0)),
                            "Ising diagonal interaction");
    }

    static PairKey key(Site a, Site b, Site c, Site d) {
        if (b < a)
            std::swap(a, b);
        if (d < c)
            std::swap(c, d);
        return {{a.basis, b.basis, b.cell - a.cell},
                {c.basis, d.basis, d.cell - c.cell},
                c.cell - a.cell};
    }

    // A fixed exterior changes denominators only on incident active
    // sites. No exterior product state enters the wave basis.
    void boundary(const Cluster &cluster, const std::vector<Site> &sites, const FinitePair &base,
                  Hops &h, Interactions &w, CoupledKernels *joint) {
        // The boundary shifts H0 diagonally. With no leakage from
        // grades zero and one, the positive-order hopping is just P1 V P1
        // and the vacuum correction is independent of the exterior.
        if (!p.ising)
            return;
        if (!target && !closed.empty() &&
            std::all_of(cluster.begin(), cluster.end(), [&](auto x) { return closed[x.term]; })) {
            ++out.pairs.closed_boundaries;
            return;
        }
        std::map<Site, std::vector<Link>> links;
        for (int i = 0; i < int(sites.size()); ++i) {
            auto a = sites[i];
            for (int b = 0; b < int(model.bonds.size()); ++b) {
                if (!p.diagonal_links[b])
                    continue;
                const auto &bond = model.bonds[b];
                auto add = [&](Site f, bool reverse) {
                    if (!std::binary_search(sites.begin(), sites.end(), f))
                        links[f].push_back({i, b, reverse});
                };
                if (a.basis == bond.a)
                    add({a.cell + bond.displacement, bond.b}, false);
                if (a.basis == bond.b)
                    add({a.cell - bond.displacement, bond.a}, true);
            }
        }
        if (links.empty())
            return;
        spin_graph::Label graph;
        std::vector<int> rank;
        bool reuse = false;
        if (!graphs && !closed.empty() && limits.kernel_cache_bytes && limits.excitation_graphs)
            graphs.emplace(p, ExcitationSpace{});
        if (graphs) {
            graph = (*graphs)(cluster, sites, {});
            reuse = cache.select(std::move(graph.key));
            rank.resize(sites.size());
            for (int k = 0; k < int(sites.size()); ++k)
                rank.at(graph.layout.rows.at(k)) = k;
        }
        // Build the exhaustive control lazily. Different exterior
        // configurations on the same cluster can take different paths.
        std::optional<Basis> full;
        Sparse v;
        std::vector<Real> diagonal;
        std::vector<Matrix> trials;
        std::vector<int> partners;
        auto exhaustive = [&](Site f, const Site *g, Real offset) {
            if (!full) {
                full.emplace(model, sites, limits);
                v = sparse_cluster_operator(p, cluster, *full);
                diagonal = reference_energies(p, *full);
            }
            const auto &basis = *full;
            auto shifted = diagonal;
            auto apply = [&](Site external, int level) {
                if (!links.contains(external))
                    return;
                for (auto [i, b, reverse] : links.at(external)) {
                    std::vector<Real> delta(basis.dims[i]);
                    for (int n = 1; n < basis.dims[i]; ++n)
                        delta[n] = reverse ? interaction(b, level, n) : interaction(b, n, level);
                    for (int x = 1; x < basis.size; ++x)
                        shifted[x] += delta[basis.digit(x, i)];
                }
            };
            apply(f, g && f == *g ? 2 : 1);
            if (g && f != *g)
                apply(*g, 1);
            for (auto &energy : shifted)
                energy += offset;
            out.pairs.largest_states = std::max(out.pairs.largest_states, std::size_t(basis.size));
            out.pairs.largest_frozen_states =
                std::max(out.pairs.largest_frozen_states, std::size_t(basis.size));
            if (joint) {
                if (!g && trials.empty())
                    trials = experimental::exterior_trials(basis, diagonal, v, order);
                return experimental::coupled_exterior(basis, shifted, v, order, g != nullptr,
                                                      trials);
            }
            if (target)
                return target->exterior(basis, shifted, v, order, g ? nullptr : &partners);
            return conditioned_pair(basis, shifted, v, order, g ? 2 : 1);
        };
        auto solve = [&](Site f, const Site *g) {
            // Restore the constant exterior energy during the solve. It
            // cancels from every denominator but gives the resonance
            // tolerance the same scale as an explicit larger cluster.
            auto gap = [&](Site a) {
                return out.ground.hopping.at({a.basis, a.basis, {}}).front().real();
            };
            Real offset = g && target ? target->energy : gap(f);
            if (g && !target) {
                offset += gap(*g);
                auto pos = out.pairs.coefficients.find(key(f, *g, f, *g));
                if (pos != out.pairs.coefficients.end())
                    offset += pos->second.front().real();
            }
            if (!std::isfinite(offset))
                throw std::runtime_error("nonfinite frozen Ising energy");
            IsingBoundaryCache::Signature sig;
            if (reuse) {
                sig.offset = offset;
                auto decorate = [&](Site external, int occupation) {
                    if (!links.contains(external))
                        return;
                    for (auto [i, b, reverse] : links.at(external))
                        sig.links.push_back(
                            {rank[i], graphs->reference_color(b, reverse), occupation});
                };
                decorate(f, g && f == *g ? 2 : 1);
                if (g && f != *g)
                    decorate(*g, 1);
                if (target && !g)
                    for (int i : partners)
                        sig.links.push_back({rank[i], 0, 0});
                std::sort(sig.links.begin(), sig.links.end());
                if (auto hit = cache.find(sig, g != nullptr, graph.layout))
                    return std::move(*hit);
            }
            try {
                std::vector<Site> frozen{f};
                if (g) {
                    ++out.pairs.two_frozen_solves;
                    frozen.push_back(*g);
                } else
                    ++out.pairs.one_frozen_solves;
                // The compact and cache layouts contain only the separate sectors.
                if (joint)
                    return exhaustive(f, g, offset);
                auto result = compact_ising(p, cluster, sites, order, {}, limits, out.pairs, frozen,
                                            offset, target, target && !g ? &partners : nullptr);
                if (!result)
                    result = exhaustive(f, g, offset);
                if (reuse)
                    cache.save(std::move(sig), g != nullptr, graph.layout, *result);
                return std::move(*result);
            } catch (const std::runtime_error &e) {
                std::ostringstream msg;
                msg << e.what() << ", frozen exterior grade " << (g ? 2 : 1);
                auto describe = [&](Site s) {
                    msg << " " << s.basis << "@(" << s.cell[0] << "," << s.cell[1] << ","
                        << s.cell[2] << ")";
                };
                describe(f);
                if (g)
                    describe(*g);
                msg << ", active";
                for (auto s : sites)
                    describe(s);
                throw std::runtime_error(msg.str());
            }
        };
        auto add = [&](auto &table, const auto &k, std::size_t n, Complex value) {
            if (value != Complex{})
                table.try_emplace(k, order + 1).first->second[n] += value;
        };
        if (target) {
            // H_shell already includes free motion. Subtract only the
            // active vacuum, including when both occupants are frozen.
            std::set<std::pair<Site, Site>> outside;
            for (const auto &[f, _] : links) {
                partners.clear();
                for (int i = 0; i < int(sites.size()); ++i)
                    if (target->contains(sites[i], f))
                        partners.push_back(i);
                if (!partners.empty()) {
                    auto block = solve(f, nullptr);
                    for (int i : partners)
                        for (int j : partners)
                            for (std::size_t n = 1; n <= order; ++n)
                                add(w, key(sites[i], f, sites[j], f), n,
                                    block.hopping[n](i, j) - (i == j ? base.vacuum.c[n] : 0));
                }
                // Only one end of an exterior pair has to touch the cluster.
                auto visit = [&](Site g) {
                    if (!std::binary_search(sites.begin(), sites.end(), g))
                        outside.emplace(std::min(f, g), std::max(f, g));
                };
                for (const auto &t : target->types) {
                    if (t.a == f.basis)
                        visit({f.cell + t.relative, t.b});
                    if (t.b == f.basis)
                        visit({f.cell - t.relative, t.a});
                }
            }
            for (const auto &[f, g] : outside) {
                auto energy = solve(f, &g).vacuum;
                for (std::size_t n = 1; n <= order; ++n)
                    add(w, key(f, g, f, g), n, energy.c[n] - base.vacuum.c[n]);
            }
            return;
        }
        std::map<Site, Series> single;
        for (const auto &[f, _] : links) {
            auto block = solve(f, nullptr);
            for (std::size_t n = 1; n <= order; ++n) {
                const HoppingKey single{f.basis, f.basis, {}};
                add(h, single, n, block.vacuum.c[n] - base.vacuum.c[n]);
                if (joint) {
                    add(joint->single, single, n, block.single_block[n](0, 0) - base.vacuum.c[n]);
                    for (int i = 0; i < int(sites.size()); ++i) {
                        auto a = std::min(sites[i], f), b = std::max(sites[i], f);
                        ConversionKey k{
                            {a.basis, b.basis, b.cell - a.cell}, f.basis, f.cell - a.cell};
                        add(joint->conversion, k, n, block.conversion[n](i, 0));
                    }
                }
                for (int i = 0; i < int(sites.size()); ++i)
                    for (int j = 0; j < int(sites.size()); ++j)
                        add(w, key(sites[i], f, sites[j], f), n,
                            block.hopping[n](i, j) - base.hopping[n](i, j));
            }
            single.emplace(f, std::move(block.vacuum));
        }
        for (auto it = single.begin(); it != single.end(); ++it)
            for (auto jt = it; jt != single.end(); ++jt) {
                Site f = it->first, g = jt->first;
                if (f == g && model.atoms[f.basis].twice_spin < 2)
                    continue;
                auto energy = solve(f, &g).vacuum;
                for (std::size_t n = 1; n <= order; ++n)
                    add(w, key(f, g, f, g), n,
                        (energy.c[n] - it->second.c[n]) - (jt->second.c[n] - base.vacuum.c[n]));
            }
    }

  public:
    IsingWeights(const Prepared &prepared, const Limits &l, PairResult &result,
                 Target *shell = nullptr)
        : p(prepared), model(*p.model), limits(l), out(result), target(shell),
          order(out.pairs.order), cache(l.kernel_cache_bytes, result.pairs) {
        // Shell cache keys include the projector. Keeping this reuse
        // independent permits a like-for-like exhaustive control.
        if (!out.pairs.coupled && l.ising_boundary_reuse &&
            (target || (l.compact_states && l.reference_certificate))) {
            for (const auto &t : p.terms) {
                const int da = model.atoms[t.sites.front().basis].twice_spin + 1;
                auto grade = [da](int k) { return k % da + k / da; };
                bool invariant = true;
                for (int j = 0; j < t.h.cols(); ++j)
                    for (int i = 0; i < t.h.rows(); ++i)
                        if (t.h(i, j) != Complex{} && grade(i) != grade(j) &&
                            std::min(grade(i), grade(j)) <= 1)
                            invariant = false;
                closed.push_back(invariant);
            }
        }
        auto seed = [&](Site a, Site b, Real u) {
            if (u != 0)
                out.pairs.coefficients.try_emplace(key(a, b, a, b), order + 1).first->second[0] +=
                    u;
        };
        std::vector<Real> gaps;
        for (int i = 0; i < int(model.atoms.size()); ++i) {
            Site site{{}, i};
            std::vector<Real> levels(model.atoms[i].twice_spin + 1);
            for (const auto &term : reference_terms(p, {site}))
                for (int n = 1; n <= std::min(2, int(levels.size() - 1)); ++n)
                    levels[n] += term.cost[n];
            if (!(levels[1] > 0) || (levels.size() > 2 && !(levels[2] > 0)))
                throw std::runtime_error("nonpositive isolated Ising excitation gap");
            gaps.push_back(levels[1]);
            auto &h = out.ground.hopping[{i, i, {}}];
            h.resize(order + 1);
            h[0] = levels[1];
            if (out.pairs.coupled)
                out.pairs.coupled->single[{i, i, {}}] = h;
            if (levels.size() > 2)
                seed(site, site, levels[2] - 2 * levels[1]);
        }
        for (int i = 0; p.ising && i < int(model.bonds.size()); ++i) {
            const auto &b = model.bonds[i];
            Real u = interaction(i, 1, 1);
            if (!(gaps[b.a] + gaps[b.b] + u > 0))
                throw std::runtime_error("nonpositive Ising two-particle gap");
            seed({{}, b.a}, {b.displacement, b.b}, u);
        }
        if (shell)
            shell->select(out, gaps, p, limits);
    }

    void reduce(const Cluster &cluster, const std::vector<Site> &sites, const FinitePair &base,
                Hops h, Interactions w, std::optional<CoupledKernels> joint,
                glc::detail::inventory_budget &storage) {
        {
            ScopedTiming timing(out.ground.phase_seconds, "ising_frozen_boundary");
            boundary(cluster, sites, base, h, w, joint ? &*joint : nullptr);
        }
        auto vacuum = base.vacuum;
        auto merge = [&](auto &dst, const auto &src, int sign, std::size_t first) {
            for (const auto &[k, series] : src) {
                auto &row = dst.try_emplace(k, order + 1).first->second;
                for (std::size_t n = first; n <= order; ++n)
                    row[n] += Real(sign) * series[n];
            }
        };
        // The sum over anchor translations commutes with subtraction.
        // Occurrences of the same canonical child still count separately.
        for (const auto &sub : proper_subsets(cluster)) {
            auto child = previous.find(canonicalize(p, sub).terms);
            if (child == previous.end())
                continue;
            vacuum = vacuum - child->second.vacuum;
            merge(h, child->second.h, -1, sub.size());
            merge(w, child->second.w, -1, sub.size());
            if (joint) {
                merge(joint->single, child->second.joint->single, -1, sub.size());
                merge(joint->conversion, child->second.joint->conversion, -1, sub.size());
            }
        }
        auto check = [&](Real x) {
            out.pairs.forbidden_weight_residual = std::max(out.pairs.forbidden_weight_residual, x);
            if (!std::isfinite(x) || x > 1e-9L * (1 + base.perturbation_norm))
                throw std::runtime_error("Ising pair subtraction left a forbidden coefficient");
        };
        for (std::size_t n = 0; n < cluster.size(); ++n) {
            check(std::abs(vacuum.c[n]));
            vacuum.c[n] = 0;
        }
        // Two orientations can accumulate anchors in different orders.
        // Check the raw defect before rounding to a Hermitian sparse table.
        auto clean = [&](auto &table, auto reverse) {
            for (auto &[k, row] : table) {
                auto other = reverse(k);
                if (other < k && table.contains(other))
                    continue;
                auto &partner = table.try_emplace(other, order + 1).first->second;
                for (std::size_t n = 0; n <= order; ++n) {
                    Complex z = std::conj(partner[n]);
                    if (!std::isfinite(std::abs(z)) ||
                        std::abs(z - row[n]) > 1e-10L * (1 + std::abs(z)))
                        throw std::runtime_error("non-Hermitian Ising boundary weight");
                    row[n] = (row[n] + z) * Real(.5);
                    partner[n] = std::conj(row[n]);
                }
            }
        };
        auto trim = [&](auto &table) {
            std::erase_if(table, [&](const auto &entry) {
                const auto &row = entry.second;
                for (std::size_t n = 0; n < cluster.size(); ++n)
                    check(std::abs(row[n]));
                return std::all_of(row.begin() + cluster.size(), row.end(),
                                   [](Complex z) { return z == Complex{}; });
            });
        };
        auto reverse_hop = [](HoppingKey k) {
            return HoppingKey{k.b, k.a, Cell{} - k.displacement};
        };
        clean(h, reverse_hop);
        trim(h);
        clean(w, [](PairKey k) { return PairKey{k.column, k.row, Cell{} - k.displacement}; });
        trim(w);
        if (joint) {
            clean(joint->single, reverse_hop);
            trim(joint->single);
            // The adjoint conversion is implicit, not a second table.
            trim(joint->conversion);
            merge(out.pairs.coupled->single, joint->single, 1, cluster.size());
            merge(out.pairs.coupled->conversion, joint->conversion, 1, cluster.size());
        }
        out.ground.energy = out.ground.energy + vacuum;
        merge(out.ground.hopping, h, 1, cluster.size());
        merge(out.pairs.coefficients, w, 1, cluster.size());
        if (cluster.size() < order) {
            storage.key(previous, cluster);
            storage.payload(vacuum);
            storage.payload(h);
            storage.payload(w);
            if (joint) {
                storage.payload(joint->single);
                storage.payload(joint->conversion);
            }
            previous.emplace(
                cluster, Weight{std::move(vacuum), std::move(h), std::move(w), std::move(joint)});
        }
    }
};
} // namespace glc::pair_detail
