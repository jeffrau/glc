#pragma once
#include "glc/expansions.hpp"

namespace glc {
struct VirtualStats {
    std::vector<std::size_t> states;
    std::size_t support_bytes = 0, wave_bytes = 0, preparation_bytes = 0;
    Real gap_margin = 0, hermiticity_error = 0;
};
GroundResult virtual_hopping(const Model &, const Reference &, std::size_t, const Limits &,
                             Progress, VirtualStats &);
} // namespace glc
