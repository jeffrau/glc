#pragma once
#include "glc/expansions.hpp"
#include "reference_diagonal.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

namespace glc::pair_detail {
// A certificate for the complete product of physical multiplets, independent
// of perturbative order and of the subsequent search for accessible states.
class IsingDiagonal {
    using Term = ReferenceDiagonal::Term;
    std::vector<Term> terms;
    std::vector<int> dims;
    Real offset;

    struct Interval {
        Real lo = std::numeric_limits<Real>::infinity(), hi = -lo;
        bool valid() const {
            return lo <= hi;
        }
        void include(Real a, Real b) {
            lo = std::min(lo, a);
            hi = std::max(hi, b);
        }
    };
    // Keep grades 0,1,2 exact. After that only parity can matter.
    // bucket(a+b) == bucket(bucket(a)+bucket(b)).
    static int bucket(int n) {
        return n < 3 ? n : 3 + (n - 3) % 2;
    }
    using Bounds = std::array<Interval, 5>;
    static Bounds combine(const Bounds &a, const Bounds &b) {
        Bounds c;
        for (int i = 0; i < 5; ++i)
            if (a[i].valid())
                for (int j = 0; j < 5; ++j)
                    if (b[j].valid())
                        c[bucket(i + j)].include(a[i].lo + b[j].lo, a[i].hi + b[j].hi);
        return c;
    }

    Bounds enclose(const std::vector<int> &fixed, int &split) const {
        const int count = dims.size();
        std::vector<std::vector<Bounds>> node(count);
        std::vector<std::vector<const Term *>> tree(count);
        std::vector<int> root(count);
        std::iota(root.begin(), root.end(), 0);
        for (int i = 0; i < count; ++i) {
            node[i].resize(dims[i]);
            for (int n = 0; n < dims[i]; ++n)
                if (fixed[i] < 0 || fixed[i] == n)
                    node[i][n][bucket(n)] = {0, 0};
        }
        for (const auto &t : terms) {
            const int a = t.a, b = t.b;
            if (b < 0) {
                for (int n = 0; n < dims[a]; ++n) {
                    auto &x = node[a][n][bucket(n)];
                    x.lo += t.cost[n];
                    x.hi += t.cost[n];
                }
            } else if (fixed[a] >= 0 || fixed[b] >= 0) {
                // Replace the edge by its exact conditional onsite cost.
                const int i = fixed[a] >= 0 ? b : a;
                for (int n = 0; n < dims[i]; ++n) {
                    auto &x = node[i][n][bucket(n)];
                    Real e = t.cost[i == a ? n + t.da * fixed[b] : fixed[a] + t.da * n];
                    x.lo += e;
                    x.hi += e;
                }
            } else if (root[a] != root[b]) {
                const int from = root[b], to = root[a];
                std::replace(root.begin(), root.end(), from, to);
                tree[a].push_back(&t);
                tree[b].push_back(&t);
            } else {
                for (int i : {a, b})
                    if (split < 0 || dims[i] < dims[split])
                        split = i;
                // Relax a cycle edge only in the proof. Bound half its
                // energy at each endpoint over the opposite local level.
                for (int i : {a, b}) {
                    const int j = i == a ? b : a;
                    for (int n = 0; n < dims[i]; ++n) {
                        Interval range;
                        for (int m = 0; m < dims[j]; ++m) {
                            Real e = t.cost[i == a ? n + t.da * m : m + t.da * n];
                            range.include(e, e);
                        }
                        auto &x = node[i][n][bucket(n)];
                        x.lo += range.lo / 2;
                        x.hi += range.hi / 2;
                    }
                }
            }
        }
        // Tree messages are conditional on the level of the parent.
        // On a forest both extrema in every bucket are exact.
        auto contract = [&](auto &&self, int i, int parent) -> void {
            for (const Term *t : tree[i]) {
                const int j = i == t->a ? t->b : t->a;
                if (j == parent)
                    continue;
                self(self, j, i);
                for (int n = 0; n < dims[i]; ++n) {
                    Bounds child;
                    for (int m = 0; m < dims[j]; ++m) {
                        Real e = t->cost[i == t->a ? n + t->da * m : m + t->da * n];
                        for (int g = 0; g < 5; ++g) {
                            const auto &x = node[j][m][g];
                            if (x.valid())
                                child[g].include(x.lo + e, x.hi + e);
                        }
                    }
                    node[i][n] = combine(node[i][n], child);
                }
            }
        };
        Bounds result;
        result[0] = {offset, offset};
        for (int i = 0; i < count; ++i)
            if (root[i] == i) {
                contract(contract, i, -1);
                Bounds component;
                for (const auto &levels : node[i])
                    for (int g = 0; g < 5; ++g)
                        if (levels[g].valid())
                            component[g].include(levels[g].lo, levels[g].hi);
                result = combine(result, component);
            }
        return result;
    }

  public:
    int top;
    bool conserving = true, parity = true;
    IsingDiagonal(const Prepared &p, const Cluster &cluster, const std::vector<Site> &sites,
                  const std::vector<Site> &frozen, Real shift)
        : terms(reference_terms(p, sites, frozen)), offset(shift), top(2 - int(frozen.size())) {
        for (auto s : sites)
            dims.push_back(p.model->atoms[s.basis].twice_spin + 1);
        // Every nonzero matrix element counts, even if a cancellation
        // between terms might restore a symmetry. Probes can change grade.
        for (auto instance : cluster) {
            const auto &t = p.terms.at(instance.term);
            const int da = p.model->atoms[t.sites[0].basis].twice_spin + 1;
            auto grade = [da](int k) { return k % da + k / da; };
            for (int j = 0; j < t.h.cols(); ++j)
                for (int i = 0; i < t.h.rows(); ++i)
                    if (t.h(i, j) != Complex{}) {
                        int delta = grade(i) - grade(j);
                        conserving &= delta == 0;
                        parity &= delta % 2 == 0;
                    }
        }
    }

    Real operator()(const std::string &state) const {
        Real e = offset;
        for (const auto &t : terms)
            e += t.cost[state[t.a] + (t.b < 0 ? 0 : t.da * state[t.b])];
        return e;
    }

    bool certifies(Real shell = 0) const {
        Real scale = std::abs(offset);
        for (const auto &t : terms) {
            Real largest = 0;
            for (Real e : t.cost) {
                if (!std::isfinite(e))
                    return false;
                largest = std::max(largest, std::abs(e));
            }
            scale += largest;
        }
        if (!std::isfinite(scale) || scale == 0)
            return false;
        // Larger than the relative tolerance of screen(), with headroom
        // for changes in summation order and interval arithmetic.
        const Real margin = scale * (2e-12L + 64 * (dims.size() + terms.size() + 1) *
                                                  std::numeric_limits<Real>::epsilon());
        std::vector<int> fixed(dims.size(), -1);
        // The shell energy and vacuum threshold stay fixed across branches.
        // A relaxed loop can obscure a gap. Condition on every level of
        // one endpoint and try the smaller graphs. Limit proof work only:
        // an unfinished proof still requires the exhaustive component test.
        int remaining = 256;
        auto verify = [&](auto &&self) -> bool {
            int split = -1;
            --remaining;
            auto bounds = enclose(fixed, split);
            if (separated(bounds, margin, shell))
                return true;
            if (!shell || split < 0 || remaining < dims[split])
                return false;
            for (int n = 0; n < dims[split]; ++n) {
                fixed[split] = n;
                if (!remaining || !self(self))
                    return false;
            }
            fixed[split] = -1;
            return true;
        };
        return verify(verify);
    }

  private:
    bool separated(const Bounds &bounds, Real margin, Real shell) const {
        // Only the unconditioned vacuum must be the ground state.
        if (top == 2)
            for (int j = 1; j < 5; ++j)
                if (bounds[j].valid() && !(bounds[j].lo > margin))
                    return false;
        if (conserving)
            return true;
        if (shell > 0) {
            // A direct shell only needs separation at its own energy.
            // The caller separately checks every configuration at grade top.
            for (int j = 0; j < 5; ++j) {
                if (j == top || (parity && (j - top) % 2) || !bounds[j].valid())
                    continue;
                if (!(bounds[j].lo - shell > margin || shell - bounds[j].hi > margin))
                    return false;
            }
            return true;
        }
        for (int i = 0; i <= top; ++i)
            for (int j = 0; j < 5; ++j) {
                if (i == j || (parity && (i - j) % 2) || !bounds[i].valid() || !bounds[j].valid())
                    continue;
                if (!(bounds[i].lo - bounds[j].hi > margin || bounds[j].lo - bounds[i].hi > margin))
                    return false;
            }
        return true;
    }
};
} // namespace glc::pair_detail
