#pragma once
#include "glc/expansions.hpp"

namespace glc {
// One static insertion in the reference frame. Empty diagonals mean zero.
// Certify the *physical* source before constructing any reduced matrices.
struct SiteProbe {
    std::vector<std::vector<Real>> onsite, bonds;
    SiteProbe(const Model &m) : onsite(m.atoms.size()), bonds(m.bonds.size()) {}
    bool spin(const Model &, const Reference &, std::size_t order, const Vec3 &,
              const std::vector<Real> &weights, bool moment);
    bool bond(const Model &, const Reference &, std::size_t order, int id, const Tensor &);
    bool matrix(const Model &, const Reference &, std::size_t order, bool link, int id,
                const Matrix &);
    void apply(Prepared &) const;
};
bool use_site_probe(const Model &, const Reference &, std::size_t order, const Limits &);
void check_site_preparation(const Model &, std::size_t order, bool bounded, std::size_t bytes);
GroundResult bounded_site_expectation(const Model &, const SiteProbe &, const Reference &,
                                      std::size_t order, Limits, Progress);
} // namespace glc
