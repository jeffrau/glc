#pragma once
#include "abstract_sites.hpp"
#include "glc/pairs.hpp"

namespace glc::topology {
// Irreducible pair rows must retain all four labels. The order of physical
// sites changes between embeddings, and a vertex can carry several flavours.
void spin_pairs(Prepared, PairResult &, const Limits &, Progress);
struct PairEnd {
    int a, b, first, second;
    auto operator<=>(const PairEnd &) const = default;
    PairEnd sorted() const {
        if (a > b)
            return {b, a, second, first};
        return *this;
    }
    PairEnd map(const Child &c) const {
        return PairEnd{c.into.at(a), c.into.at(b), first, second}.sorted();
    }
    std::pair<PairType, Cell> place(const Sites &s) const {
        if (s[b] < s[a])
            return {{second, first, s[a].cell - s[b].cell}, s[b].cell};
        return {{first, second, s[b].cell - s[a].cell}, s[a].cell};
    }
};
// Grades 0 and 1 distinguish vacuum from occupied. A staying endpoint
// must annihilate the local vacuum for the tree bound to apply.
struct PairRules {
    bool centered = true, parity = true, linear = true;
    Real low = std::numeric_limits<Real>::max(), high = 0;
    void gap(Real e) {
        low = std::min(low, e);
        high = std::max(high, e);
    }
    void transition(int i, int j, int d, bool link) {
        const int a = i % d != 0, b = i / d != 0, c = j % d != 0, f = j / d != 0;
        linear &= a + b == c + f;
        if (link) {
            centered &= (a || c) && (b || f);
            parity &= (a ^ b) == (c ^ f);
        }
    }
    bool separated() const {
        // Require disjoint bare intervals for zero, one, two and
        // three-or-more occupied sites with room for the resonance guard.
        return low > 0 && high > 0 && high / low < Real(1.5) - 1e-10L;
    }
};
struct PairRows {
    using Key = std::pair<PairEnd, PairEnd>;
    using Row = std::vector<Complex>;
    std::map<Key, Row> rows;
    PairInteraction::Reduction stats;
    // Returns false only for a certified zero maximal weight.
    bool prepare(const Node &, std::size_t, const PairRules &);
    void add(PairEnd a, PairEnd b, std::size_t i, Complex z, std::size_t order) {
        if (z == Complex{})
            return;
        Key k{a.sorted(), b.sorted()};
        if (accept(k))
            rows.try_emplace(k, order + 1).first->second[i] += z;
    }
    void subtract(const PairRows &sub, const Child &c);
    Real clean(std::size_t minimum, Real scale);
    void emit(const Sites &sites, std::map<PairKey, Row> &table) const;
    void count(PairInteraction &) const;
    std::size_t bytes() const;

  private:
    struct Image {
        Key key;
        bool adjoint;
    };
    std::vector<Child> permutations;
    std::vector<Image> images;
    std::vector<std::size_t> ends;
    int width = 0;
    std::vector<unsigned char> allowed;
    int index(int a, int b, int c, int d) const {
        return ((a * width + b) * width + c) * width + d;
    }
    bool accept(const Key &) const;
    template <class F> void visit(F f) const {
        std::size_t i = 0, j = 0;
        for (auto &[k, v] : rows) {
            if (!stats.enabled)
                f(k, v, false);
            else
                for (auto end = ends[j++]; i < end; ++i)
                    f(images[i].key, v, images[i].adjoint);
        }
    }
};
} // namespace glc::topology
