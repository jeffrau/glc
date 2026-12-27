#pragma once
#include "compensated_sum.hpp"
#include "glc/local_clusters.hpp"
#include <algorithm>
#include <limits>
#include <mutex>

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
enum class Mode { Off, Auto, Force };
struct Request {
    Mode two_cuts = Mode::Auto, dense_supports = Mode::Auto;
    int order;
    bool dense = false, time_reversal = true, compact_corrections = true;
    // Populated only for certified single-spin Zeeman references.
    std::vector<Real> zeeman_gaps;
    Limits limits;
    std::vector<Real> betas;
    std::optional<LocalProbe> source;
};
struct Stats {
    std::size_t placements = 0, graphs = 0, skipped = 0, splits = 0, words = 0, paths = 0,
                tables = 0, memory = 0, dimension = 0;
    std::size_t hits = 0, high_water = 0, retries = 0;
    std::size_t spin_traces = 0, ladder_paths = 0, factored = 0, bridge_retries = 0;
    std::size_t double_cuts = 0, loop_cuts = 0, cut_hits = 0, arc_pairs = 0, cut_skips = 0,
                dense_supports = 0;
    std::size_t coefficient_bytes = 0, cut_work_skips = 0, cut_channel_skips = 0,
                cut_memory_skips = 0, max_cut_channels = 0, max_input_factors = 0,
                compact_links = 0, certified_links = 0, matrix_unit_links = 0,
                factor_mismatches = 0, corrected_links = 0, max_corrected_channels = 0;
    Real forbidden = 0;
};
struct Result {
    std::optional<int> spins;
    std::vector<Grid> pressure;
    std::vector<Stats> stats;
    Real infinite_mean = 0;
    bool conserved = false, bridges = false, antiunitary = false;
    int workers = 1;
    double preparation = 0, traces = 0, subtraction = 0;
};
// Edges and the endpoint operators left by cuts are distinct events.
// The latter are labelled derivatives, even for identical matrices.
struct Event {
    int u, v, id, count;
};
using Events = std::vector<Event>;

struct Edge {
    int u, v, term;
};
struct Support {
    std::vector<int> basis;
    std::vector<Edge> edges;
};
inline constexpr std::size_t max_repaired_channels = 32;
struct Repair {
    std::once_flag checked;
    std::vector<Factor> factors;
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
    std::unique_ptr<Repair[]> repairs{};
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
template <class Visit> bool transitions(const Problem &p, const FactoredOperator &op, Visit visit) {
    const int n =
        op.left_dimension() * (op.sites.size() == 1 ? 1 : op.factors.front().right.rows());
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
// Mark one event at time zero. With k copies there are k possible
// markings, even when the cyclic word has a shorter period. Leave the
// other positions sorted so next_permutation visits each arrangement once.
template <class Emit> void cyclic_words(const std::vector<int> &counts, Emit emit) {
    const int anchor = int(std::max_element(counts.begin(), counts.end()) - counts.begin());
    if (counts.empty() || !counts[anchor])
        throw std::logic_error("empty strong coupling word");
    std::vector<int> word{anchor};
    for (int i = 0; i < int(counts.size()); ++i)
        word.insert(word.end(), counts[i] - (i == anchor), i);
    if (word.size() > 12)
        throw std::logic_error("strong coupling word length");
    do {
        emit(word, counts[anchor]);
    } while (std::next_permutation(word.begin() + 1, word.end()));
}

// paths returns normalized traces using every support at least once.
// dense returns the logarithm of the full normalized trace.
std::vector<Grid> paths(const Problem &, const Support &, Stats &);
bool zeeman_sites(const OperatorModel &);
std::vector<Real> zeeman_reference(OperatorModel &);
Matrix zeeman_probe(const LocalSystem &, const Matrix &);
std::vector<Grid> zeeman(const Problem &, const Support &, Stats &);
Result solve(OperatorModel, const Request &, Progress);
} // namespace strong
} // namespace glc
