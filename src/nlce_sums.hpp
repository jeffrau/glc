#pragma once
#include "nlce_negativity.hpp"

namespace glc::experimental::nlce_detail {
// Accumulate one trace across all eigenvector batches. Normalization and
// disconnected terms use the complete ensemble, never a single batch.
struct trace_sum {
    std::vector<Complex> value, correction;
    explicit trace_sum(Size points) : value(points), correction(points) {}
    void add(Size k, Complex z) {
        detail::add_compensated(value[k], correction[k], z);
    }
    void scale(Size k, Real factor) {
        value[k] *= factor;
        correction[k] *= factor;
    }
    void finish() {
        for (Size i = 0; i < value.size(); ++i)
            value[i] += correction[i];
    }
};

// Scratch for one signature across all its column batches. The admitted
// storage is shared between ordered time pairs and non-scalar Kubo pairs.
Size reserve_sums(Job &, const NLCERequest &, Size measurement_bytes);

inline constexpr Size max_bands = 12;
class spectral_sums {
    Job &job;
    const std::vector<Real> &times;
    const std::vector<Ensemble> &thermal;
    time_summation method = time_summation::direct;
    Real step = 0, duration = 0;
    Size half = 0, stride = 0;
    // Positive betas in descending order. Bands share one accumulator
    // per level and pair, irrespective of the number of column batches.
    std::vector<Size> cold_first;
    std::array<Size, max_bands> ends{};
    Size bands = 0;
    void choose_kubo(const NLCERequest &, Real span, Size pairs, Size &available);
    trace_sum moments{0}, levels{0};
    void choose_time(const NLCERequest &, Real span, Size pairs, Size available);
    void advance(Real gap, Complex weight, trace_sum &out) const;

  public:
    spectral_sums(Job &, const NLCERequest &, const Energies &, const std::vector<Ensemble> &,
                  Size dynamic, Size response);
    void add_time(Size pair, Real gap, Complex weight, trace_sum &out);
    void finish_time(Size pair, trace_sum &out);
    void add_kubo(Size pair, int i, int j, Real gap, Complex weight, trace_sum &out);
    void finish_kubo(Size pair, trace_sum &out);
};
} // namespace glc::experimental::nlce_detail
