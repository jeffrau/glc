#pragma once
#include "glc/expansions.hpp"
#include <optional>
namespace glc {
struct BandBranch {
    Series energy;
    int multiplicity = 1;
    int splitting_order = -1;
    std::optional<Series> slope, curvature;
};
std::vector<Matrix> hopping_matrix_series(const Model &, const GroundResult &, Vec3 q);
std::vector<BandBranch> band_branches(const Model &, const GroundResult &, Vec3 q,
                                      std::optional<Vec3> direction = {}, Real tolerance = 1e-12L);
} // namespace glc
