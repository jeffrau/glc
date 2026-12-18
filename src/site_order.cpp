#include "site_order.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace glc {
namespace {
// A visit count proves that a coefficient vanishes. To skip an entire
// reference screen as well, bound the cost of every occupied configuration
// on every support the unrestricted enumerator would have visited.
bool separated(const Prepared &p, std::size_t maximum, bool excitations) {
    if (!p.bounded_frames.empty())
        return false; // The level-truncation certificate uses its own full-spin bounds.
    struct Vertex {
        std::vector<Real> single;
        std::array<std::vector<Real>, 2> savings;
        Real base = 0;
    };
    std::vector<Vertex> vertices(p.onsite.size());
    Real scale = 0;
    for (std::size_t a = 0; a < vertices.size(); ++a) {
        const auto &h = p.onsite[a];
        auto &v = vertices[a];
        Real largest = 0;
        for (int i = 1; i < h.rows(); ++i) {
            const Real x = (h(i, i) - h(0, 0)).real();
            if (!std::isfinite(x))
                return false;
            v.single.push_back(x);
            largest = std::max(largest, std::abs(x));
        }
        v.base = *std::min_element(v.single.begin(), v.single.end());
        scale += largest;
    }
    // Attribute the whole cost of a boundary bond to its occupied end
    // and half of an internal bond to each end. Minimize each independently.
    if (p.ising) {
        for (std::size_t k = 0; k < p.model->bonds.size(); ++k) {
            const auto &b = p.model->bonds[k];
            const auto &h = p.bond_h[k];
            const int da = p.onsite[b.a].rows(), db = p.onsite[b.b].rows();
            auto cost = [&](int i) { return (h(i, i) - h(0, 0)).real(); };
            Real both = std::numeric_limits<Real>::infinity(), largest = 0;
            for (int i = 1; i < h.rows(); ++i) {
                const Real x = cost(i);
                if (!std::isfinite(x))
                    return false;
                if (i % da && i / da)
                    both = std::min(both, x);
                largest = std::max(largest, std::abs(x));
            }
            scale += 2 * largest;
            auto endpoint = [&](int a, int d, int stride, bool later) {
                auto &v = vertices[a];
                Real frozen = std::numeric_limits<Real>::infinity();
                for (int i = 1; i < d; ++i) {
                    Real x = cost(i * stride);
                    v.single[i - 1] += x;
                    frozen = std::min(frozen, x);
                }
                v.base += frozen;
                v.savings[later].push_back(std::max(Real(0), frozen - both / 2));
            };
            const bool later = Site{{}, b.a} < Site{b.displacement, b.b};
            endpoint(b.a, da, 1, later);
            endpoint(b.b, db, da, !later);
        }
    }
    const Real margin = scale * maximum *
                        (2e-13L + 64 * (p.model->bonds.size() + maximum + 1) *
                                      std::numeric_limits<Real>::epsilon());
    if (!std::isnormal(margin))
        return false;
    Real highest = 0;
    if (excitations)
        for (const auto &v : vertices)
            highest = std::max(highest, v.single.front());
    for (auto &v : vertices) {
        for (std::size_t i = 0; i < v.single.size(); ++i)
            if (!(v.single[i] > margin + (i ? highest : 0)))
                return false;
        for (auto &side : v.savings) {
            std::sort(side.begin(), side.end(), std::greater<>());
            side.insert(side.begin(), 0);
            side.resize(maximum, 0);
            for (std::size_t i = 1; i < maximum; ++i)
                side[i] += side[i - 1];
        }
    }
    // Sort occupied sites lexicographically. The site of rank i has at
    // most i occupied neighbours before it and r-1-i after it. Physical
    // bonds are unique. Deduct the largest possible savings on each side.
    for (std::size_t r = 2; r <= maximum; ++r) {
        Real lower = 0;
        for (std::size_t i = 0; i < r; ++i) {
            Real least = std::numeric_limits<Real>::infinity();
            for (auto &v : vertices) {
                least = std::min(least, v.base - v.savings[0][i] - v.savings[1][r - 1 - i]);
            }
            lower += least;
        }
        if (!(lower > highest + margin))
            return false;
    }
    return true;
}
} // namespace

SiteOrder site_order(const Prepared &p, const Limits &limits, std::size_t order,
                     std::size_t external_changes, bool excitations) {
    SiteOrder bound;
    bound.limit = bound.sites(order, external_changes);
    if (!limits.selection_rules || !limits.site_charge_pruning || p.terms.empty())
        return bound;
    // Inspect V after freezing and centering, never the physical bond list.
    // Conditional one-end transitions on a two-site term stay on the general path.
    for (const auto &term : p.terms)
        if (term.sites.size() != 1 && (term.h.array() != Complex{}).any())
            return bound;
    bound.onsite = true;
    // Only the reduced support must fit the enumerator. The energy bound
    // must still cover every size up to the original, unrestricted support.
    const auto reduced = bound.sites(order, external_changes);
    if (limits.reference_certificate && bound.limit && reduced <= max_induced_sites &&
        separated(p, bound.limit, excitations))
        bound.limit = reduced;
    return bound;
}
} // namespace glc
