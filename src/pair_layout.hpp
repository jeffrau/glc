#pragma once
#include "glc/pairs.hpp"
#include <set>

namespace glc::pair_detail {
// The free Bloch problem has one row per retained flavor. Coincidence is
// determined by physical block and cell, independently of that row index.
struct Layout {
    struct Flavor {
        Vec3 position;
        int block;
        bool allow_double;
    };
    int dimension;
    int normalization;
    std::vector<Flavor> atoms;
    Layout(const Model &m, const PairResult &r)
        : Layout(m, r.ground, r.pairs) {}
    Layout(const Model &m, const GroundResult &ground, const PairInteraction &pairs)
        : dimension(m.dimension),
          normalization(ground.normalization_sites ? ground.normalization_sites
                                                     : int(m.atoms.size())) {
        m.validate();
        if (pairs.flavored_hard_core) {
            std::pair<int, int> previous{-1, 0};
            for (const auto &f : ground.flavors) {
                if (f.basis < 0 || f.basis >= int(m.atoms.size()) || f.level <= 0 ||
                    std::pair{f.basis, f.level} <= previous)
                    throw std::invalid_argument("unordered pair flavor list");
                previous = {f.basis, f.level};
                atoms.push_back({m.atoms[f.basis].position, f.basis, false});
            }
        } else {
            for (int a = 0; a < int(m.atoms.size()); ++a)
                atoms.push_back({m.atoms[a].position, a, m.atoms[a].twice_spin > 1});
        }
        if (atoms.empty() || normalization <= 0)
            throw std::invalid_argument("invalid pair layout");
    }
    bool allowed(int a, int b) const {
        return atoms[a].block != atoms[b].block || (a == b && atoms[a].allow_double);
    }
};
inline bool valid_pair_type(const Layout &layout, PairType t) {
    const int n = layout.atoms.size();
    if (t.a < 0 || t.a >= n || t.b < 0 || t.b >= n)
        return false;
    return t.relative > Cell{} || (t.relative == Cell{} && t.a <= t.b && layout.allowed(t.a, t.b));
}
} // namespace glc::pair_detail
