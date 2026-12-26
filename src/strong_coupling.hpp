#pragma once
#include "compensated_sum.hpp"
#include "glc/local_clusters.hpp"
#include <limits>

namespace glc {
CompiledModel compile_thermal_product(OperatorModel, std::size_t);
namespace strong {
// Independent derivatives at s=0. There are no mixed beta/source
// derivatives here. bb and ss are actual second derivatives.
struct Jet {
    Real v = 0, b = 0, bb = 0, s = 0, ss = 0;
    Jet operator+(Jet y) const {
        return {v + y.v, b + y.b, bb + y.bb, s + y.s, ss + y.ss};
    }
    Jet operator*(Real x) const {
        return {v * x, b * x, bb * x, s * x, ss * x};
    }
    Jet operator-(Jet y) const {
        return *this + y * (-1);
    }
    Jet operator*(Jet y) const {
        return {v * y.v, b * y.v + v * y.b, bb * y.v + 2 * b * y.b + v * y.bb, s * y.v + v * y.s,
                ss * y.v + 2 * s * y.s + v * y.ss};
    }
    Jet inverse() const {
        const Real a = 1 / v;
        return {a, -b * a * a, (2 * b * b * a - bb) * a * a, -s * a * a,
                (2 * s * s * a - ss) * a * a};
    }
    Jet log() const {
        return {std::log(v), b / v, (bb - b * b / v) / v, s / v, (ss - s * s / v) / v};
    }
};
struct Sum {
    Jet value, error;
    void add(Jet x) {
        for (auto p : {&Jet::v, &Jet::b, &Jet::bb, &Jet::s, &Jet::ss})
            detail::add_compensated(value.*p, error.*p, x.*p);
    }
    Jet get() const {
        return value + error;
    }
};
using Grid = std::vector<Jet>;
struct Request {
    int order;
    bool dense = false;
    Limits limits;
    std::vector<Real> betas;
    std::optional<LocalProbe> source;
};
struct Stats {
    std::size_t placements = 0, graphs = 0, skipped = 0, splits = 0, words = 0, paths = 0,
                tables = 0, memory = 0, dimension = 0;
    std::size_t hits = 0, high_water = 0, retries = 0;
    Real forbidden = 0;
};
struct Result {
    std::optional<int> spins;
    std::vector<Grid> pressure;
    std::vector<Stats> stats;
    Real infinite_mean = 0;
    bool conserved = false, bridges = false;
    int workers = 1;
    double preparation = 0, traces = 0, subtraction = 0;
};
struct Edge {
    int u, v, term;
};
struct Support {
    std::vector<int> basis;
    std::vector<Edge> edges;
};
struct Problem {
    const Request &r;
    const CompiledModel &model;
    std::vector<std::vector<Real>> energy;
    std::vector<Matrix> q;
    std::vector<Grid> sites;
    std::vector<bool> clean_rotation;
    std::vector<Real> charge_error;
    bool conserved = false, bridges = false;
    std::size_t budget = 0;
};
// Only clean up roundoff after a nontrivial numerical change of basis.
// Unrotated inputs, dense controls and selection_rules=false retain tiny terms.
inline Real rotation_error(Real scale) {
    return 64 * std::numeric_limits<Real>::epsilon() * scale;
}
Real transition_error(const Problem &, const FactoredOperator &);

// The operator has already passed the adjoint checks. Read one triangle,
// as in a Hermitian eigensolve. The opposite transition must be its exact
// conjugate, including when an entry is on the pruning threshold.
template <class Visit>
bool transitions(const Problem &p, const FactoredOperator &op, Visit visit) {
    const int n = op.left_dimension() *
                  (op.sites.size() == 1 ? 1 : op.factors.front().right.rows());
    const Real floor = transition_error(p, op);
    for (int j = 0; j < n; ++j)
        for (auto [i, z] : op.column(j)) {
            if (i < j)
                continue;
            if (i == j)
                z = z.real();
            if (z == Complex{} || (floor && std::abs(z) <= floor))
                continue;
            if (!visit(i, j, z))
                return false;
        }
    return true;
}
// paths returns normalized traces using every support at least once.
// dense returns the logarithm of the full normalized trace.
std::vector<Grid> paths(const Problem &, const Support &, Stats &);
Result solve(OperatorModel, const Request &, Progress);
} // namespace strong
} // namespace glc
