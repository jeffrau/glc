#pragma once
#include "colored_graph.hpp"
#include "compensated_sum.hpp"
#include "glc/nlce.hpp"

namespace glc::experimental::nlce_detail {
inline void check(bool ok, const std::string &what) {
    if (!ok)
        throw std::invalid_argument("NLCE: " + what);
}
using Size = std::size_t;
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
struct Entry {
    int i, j; // first index varies fastest, j=-1 for a local operator
    const Matrix *op;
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
struct Measurement {
    std::vector<Insertion> ops;
    Values raw;
};
struct Job {
    Problem h;
    std::vector<Measurement> measurements;
    Size width = 0;
    Size bytes = 0, largest = 0, sectors = 0;
    Size generators = 0, reused_components = 0, reused_states = 0;
    std::map<Size, Size> dense_blocks, iterative_blocks;
    Size iterative_min = 0, retry_limit = 0, max_iterations = 0, dense_retries = 0, restarts = 0;
    Real max_relative_residual = 0, uncertainty = 0;
    Size label_responses = 0, batch_columns = 0;
    bool projected = false, labels = false, has_labels = false;
    int grade = 0;
    std::optional<Real> gap;
    std::exception_ptr error;
};
// Solvers own workspace admission and finite observables. Geometry,
// embedding multiplicities and subtraction stay in the planner.
struct FiniteSolver {
    Size (*estimate)(Job &, const NLCERequest &);
    void (*solve)(Job &, const NLCERequest &);
};
extern const FiniteSolver dense_ed, iterative_ed;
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
