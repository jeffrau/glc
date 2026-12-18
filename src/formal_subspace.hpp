#pragma once
#include "glc/band_series.hpp"
namespace glc::formal {
using Frame = std::vector<Matrix>;
struct Subspace {
    BandBranch branch;
    Frame frame;
};
// H is a Hermitian series restricted to the isolated subspace. The frame
// embeds this basis into the original Hilbert space at each known power.
std::vector<Subspace> resolve(std::vector<Matrix> h, Frame frame, Real tolerance = 1e-11L);
} // namespace glc::formal
