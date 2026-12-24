#pragma once
#include "glc/series.hpp"
#include <complex>
#include <optional>
#include <string>
#include <utility>
#include <vector>
namespace glc {
using PoleValue = std::complex<double>;

struct PoleOptions {
    bool positive = false, exclude_defective = true;
    int residue_sign = 0; // 0 accepts either sign
    std::optional<std::pair<double, double>> interval;
    std::optional<double> x_scale, f_scale;
    double real_tolerance = 1e-9, cancellation_tolerance = 1e-6, residue_tolerance = 1e-6;
};
struct PadePole {
    int m = 0, n = 0, order = 0; // highest input power used, including Dlog losses
    PoleValue position{};
    std::optional<PoleValue> residue, nearest_zero;
    std::optional<double> zero_distance, relative_separation, nearest_pole_distance;
    std::optional<double> condition, scaled_residue;
    bool defective = false;
    std::vector<std::string> flags, reasons; // observations and selection exclusions
};
struct PoleSelection {
    std::string status;
    std::optional<PoleValue> position, residue;
    std::vector<PadePole> candidates, rejected;
};
struct Pade {
    std::vector<Real> numerator, denominator;
    std::vector<std::complex<double>> poles, zeros;
    Real reciprocal_condition = 0;
    int origin_power = 0; // Dlog: logarithmic derivative also includes origin_power/x.
    bool is_dlog = false;
    std::size_t near_cancellations = 0;
    Real evaluate(Real x) const;
    std::vector<PadePole> pole_diagnostics(const PoleOptions & = {}) const;
    PoleSelection select_pole(const PoleOptions & = {}) const;
};
Pade pade(const Series &, std::size_t numerator_order, std::size_t denominator_order);
// Leading power for Dlog fits up to the given total numerator + denominator degree.
std::size_t dlog_origin(const Series &, std::size_t total_degree);
Pade dlog_pade(const Series &, std::size_t numerator_order, std::size_t denominator_order);
struct PadeAnalysisOptions : PoleOptions {
    bool dlog = false;
    int max_degree = 6, min_order = 0, min_fits = 3, min_orders = 2;
    double match_tolerance = 0.03;
};
struct PadeRow {
    int m, n, order;
    std::optional<Pade> fit;
    std::string reason;
};
struct PoleOrder {
    int order, fits;
    PoleValue position, residue;
};
struct PoleBranch {
    std::vector<PadePole> members;
    std::vector<PoleOrder> by_order;
    PoleValue position{}, residue{};
    double spread = 0, residue_spread = 0;
    bool stable = false;
};
struct PoleConsensus {
    std::string status;
    std::optional<PoleValue> position, residue;
    std::optional<double> spread, residue_spread;
    int fits = 0;
    std::vector<PoleOrder> by_order;
};
struct PadeAnalysis {
    std::vector<PadeRow> approximants;
    std::vector<PadePole> poles, rejected;
    std::vector<PoleBranch> branches;
    PoleConsensus consensus;
};
PadeAnalysis pade_analysis(const Series &, const PadeAnalysisOptions & = {});
// Ordinary first-order integrated differential approximant:
// P(x) f'(x) + Q(x) f(x) = R(x), P(0)=1, f(0)=initial.
struct DifferentialApproximant {
    std::vector<Real> p, q, r;
    std::vector<std::complex<double>> singularities;
    Real initial = 0, reciprocal_condition = 0;
    Real evaluate(Real x, Real relative_tolerance = 1e-10L, Real absolute_tolerance = 1e-12L) const;
    // Python floats and the JSON serializer both use double precision.
    double evaluate_double(Real x, Real relative_tolerance = 1e-10L,
                           Real absolute_tolerance = 1e-12L) const;
};
DifferentialApproximant differential_approximant(const Series &, std::size_t p_order,
                                                 std::size_t q_order, std::size_t r_order);
} // namespace glc
