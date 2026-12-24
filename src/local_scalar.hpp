#pragma once
#include "glc/local_clusters.hpp"
#include "glc/symmetry.hpp"

namespace glc::local_detail {
// Keep the full interaction list for subsequent response calculations.
struct OnsiteReduction {
    std::vector<FactoredOperator> original;
    std::map<int, Real> vacuum;
    std::map<int, Matrix> gaps;
};
OnsiteReduction remove_conserved_onsite(CompiledModel &, SymmetryInfo &, bool excitations,
                                        std::size_t budget);
} // namespace glc::local_detail
