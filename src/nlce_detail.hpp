#pragma once
#include "colored_graph.hpp"
#include "compensated_sum.hpp"
#include "glc/nlce.hpp"
#include "renyi.hpp"
#include <exception>
#include <functional>

namespace glc::experimental::nlce_detail {
inline void check(bool ok, const std::string &what) {
    if (!ok)
        throw std::invalid_argument("NLCE: " + what);
}
using Size = std::size_t;
inline constexpr Size mkl_auto_dimension = 1024;
inline Size product(Size a, Size b) {
    if (b && a > std::numeric_limits<Size>::max() / b)
        throw std::overflow_error("NLCE size overflow");
    return a * b;
}
inline Size plus(Size a, Size b) {
    if (a > std::numeric_limits<Size>::max() - b)
        throw std::overflow_error("NLCE size overflow");
    return a + b;
}
inline Size response_count(const NLCERequest &r) {
    const Size n = r.means.size();
    return r.susceptibilities ? r.susceptibilities->size() : product(n, plus(n, 1)) / 2;
}
// A compiled model and its request outlive all jobs. Large two-site actions
// borrow their immutable factors from these owners. Only the optional compressed
// columns are copied, once per distinct ordered operator before parallel ED.
struct Action {
    LocalMatrix local;
    const FactoredOperator *source = nullptr;
    using Item = std::pair<int, Complex>;
    std::vector<Size> offsets;
    std::vector<Item> items;
    int dimension = 0;
    bool diagonal = true, real = true, flip = true, zero = true;
    Real norm = 0;

    template <class F> void column(int x, F emit) const {
        if (!source) {
            local.column(x, emit);
        } else if (!offsets.empty()) {
            for (Size k = offsets[x]; k < offsets[x + 1]; ++k)
                emit(items[k].first, items[k].second);
        } else {
            for (const auto &[y, z] : source->column(x))
                emit(y, z);
        }
    }
};
struct Entry {
    int i, j; // first index varies fastest, j=-1 for a local operator
    const Action *op;
};
struct Insertion : Entry {
    int channel;
    Cell origin;
    bool correlation;
    int color;
};
struct Problem {
    std::vector<int> dims;
    std::vector<Entry> terms;
    Graph graph;
    Size size = 1;
    bool diagonal = true;
};
// Internal state requests keep the stable NLCERequest layout.
struct StateStats {
    Size max_steps = 0, max_vectors = 0;
    Real max_tolerance = 0, max_spread = 0;
    Real max_trace_error = 0, max_small_negative_mass = 0;
    Size transpose_block = 0, density_entries = 0, distinct_cuts = 0;
};
struct State {
    StateStats stats;
    std::map<int, StateStats> cut_orders;
    bool krylov = false;
    int vectors = 32, max_steps = 10000;
    Real tolerance = 1e-12L;
    enum class Kind { entropy, quench, ensemble, negativity };
    Kind kind = Kind::entropy;
    std::vector<std::vector<Complex>> kets;
    std::vector<Real> times;
    std::optional<Real> energy_tolerance;
    bool evolving() const {
        return kind == Kind::quench || kind == Kind::ensemble;
    }
    bool thermal_cut() const {
        return kind == Kind::negativity;
    }
    Size points() const {
        return kind == Kind::quench ? times.size() : 1;
    }
    std::vector<Plane> planes;
    std::vector<Real> indices;
};
NLCEResult run(const OperatorModel &, const NLCERequest &, State *, Progress);
struct Measurement {
    std::map<std::uint64_t, Real> cuts;
    std::vector<int> basis_sites;
    std::vector<Insertion> ops;
    Values raw;
    bool anti = false;
};
using InsertionKey = std::array<int, 4>;
// Identical matrices may require opposite time arguments or conjugate weights.
using Signature = std::pair<bool, std::vector<InsertionKey>>;
// A change of embedding can move the same operator to a different
// sublattice or Fourier position. Contract it once in canonical graph
// coordinates, then transform the labels and displacements for each copy.
inline Signature signature(Measurement &m) {
    auto key = [](const Insertion &a) {
        return InsertionKey{a.correlation ? -1 : a.channel, a.i, a.j, a.color};
    };
    std::sort(m.ops.begin(), m.ops.end(), [&](auto &a, auto &b) { return key(a) < key(b); });
    std::vector<InsertionKey> result;
    result.reserve(m.ops.size());
    for (auto &op : m.ops)
        result.push_back(key(op));
    return {m.anti, std::move(result)};
}
struct MeasurementBasis;
struct Job {
    std::shared_ptr<MeasurementBasis> basis;
    const State *state = nullptr;
    StateStats state_stats;
    Problem h;
    std::vector<Measurement> measurements;
    Size width = 0;
    Size bytes = 0, largest = 0, sectors = 0;
    Size generators = 0, reused_components = 0, reused_states = 0;
    std::map<Size, Size> dense_blocks, iterative_blocks, mkl_blocks;
    std::map<std::string, Size> mkl_routines;
    std::map<Size, Size> cuda_blocks;
    std::map<std::string, Size> cuda_routines, cuda_fallbacks;
    Size cuda_workspace = 0;
    Size sum_workspace = 0;
    Size time_direct_sums = 0, time_recurrence_sums = 0, time_moment_sums = 0;
    Size kubo_direct_sums = 0, kubo_regrouped_sums = 0;
    Size kubo_direct_terms = 0, kubo_regrouped_terms = 0;
    Size iterative_min = 0, retry_limit = 0, max_iterations = 0, dense_retries = 0, restarts = 0;
    Real max_relative_residual = 0, uncertainty = 0;
    Real dense_epsilon = std::numeric_limits<Real>::epsilon();
    Size label_responses = 0, batch_columns = 0, stream_block = 0;
    bool projected = false, labels = false, has_labels = false;
    bool sector_stream = false, sector_density = false;
    Size permutation_sites = 0, projection_entries = 0;
    std::map<Size, Size> planned_blocks;
    int grade = 0;
    std::optional<Real> gap;
    std::exception_ptr error;
};
using StateVector = Eigen::Matrix<Complex, Eigen::Dynamic, 1>;
void entanglement(Job &, const StateVector &);
void propagate(Job &, const StateVector &, const std::function<void(Size, const StateVector &)> &);
void evolve(Job &, const Eigen::Matrix<Real, Eigen::Dynamic, 1> &, const Matrix &);
// Solvers own workspace admission and finite observables. Geometry,
// embedding multiplicities and subtraction stay in the planner.
struct FiniteSolver {
    Size (*estimate)(Job &, const NLCERequest &);
    void (*solve)(Job &, const NLCERequest &);
};
extern const FiniteSolver dense_ed, iterative_ed;
Size plan_measurements(Job &, const NLCERequest &, const FiniteSolver &, NLCEOrder &,
                       Size available);
void solve_measurements(Job &, const NLCERequest &, const FiniteSolver &);
inline void accumulate(Values &y, Values &err, const Values &x, Real multiplier) {
    for (auto &[key, row] : x) {
        auto &dest = y[key], &correction = err[key];
        dest.resize(row.size());
        correction.resize(row.size());
        for (Size i = 0; i < row.size(); ++i)
            detail::add_compensated(dest[i], correction[i], row[i] * multiplier);
    }
}
inline void finish(Values &values, const Values &err) {
    for (const auto &[key, row] : err) {
        auto &dst = values.at(key);
        for (Size k = 0; k < row.size(); ++k)
            dst[k] += row[k];
    }
}
} // namespace glc::experimental::nlce_detail
