#pragma once
#include "glc/pairs.hpp"

namespace glc::pair_detail {
// The two open boxes share an ordering. The smaller is a principal prefix.
// After subtracting scalar terms, h[0] is the leading splitting operator.
struct Operators {
    std::vector<Sparse> h, exterior;
    std::vector<Matrix> sources;
    std::vector<Real> diagonal, scalar;
    bool interacting_reference = false;
    int small = 0;
};
// True if a candidate failed a check that a larger relative box can repair.
bool solve_series(const Operators &, PairSeries &);
} // namespace glc::pair_detail
