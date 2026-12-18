#include "glc/entropy.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
namespace glc {
namespace {
void finite_series(const Series &s) {
    if (s.c.empty() || std::any_of(s.c.begin(), s.c.end(), [](Real x) { return !std::isfinite(x); }))
        throw std::invalid_argument("entropy continuation requires finite series coefficients");
}
std::pair<Real, Real> powers(Real alpha, EntropyRegularization method) {
    if (!(alpha > 0) || !std::isfinite(alpha))
        throw std::invalid_argument("entropy continuation requires a finite positive low-T exponent");
    if (method == EntropyRegularization::OriginalPower) {
        if (alpha != std::floor(alpha))
            throw std::invalid_argument("original entropy regularization requires integer alpha; use fractional otherwise");
        return {alpha + 1, alpha};
    }
    return {(alpha + 1) / alpha, 1};
}
std::array<Real, 3> polynomial_jet(const std::vector<Real> &c, Real x) {
    Real value = 0, first = 0, second = 0;
    for (auto i = c.rbegin(); i != c.rend(); ++i) {
        second = second * x + 2 * first;
        first = first * x + value;
        value = value * x + *i;
    }
    return {value, first, second};
}
void check_interval(const Pade &r) {
    for (const auto *roots : {&r.poles, &r.zeros})
        for (auto z : *roots)
            if (z.real() >= -1 - 1e-10 && z.real() <= 1e-10 &&
                std::abs(z.imag()) <= 1e-9 * std::max(1., std::abs(z.real())))
                throw std::domain_error("entropy regularizer has a pole or zero on the physical interval");
    const Real endpoint = r.evaluate(-1);
    if (!(endpoint > 0) || !std::isfinite(endpoint))
        throw std::domain_error("entropy regularizer has a nonpositive or invalid ground-state endpoint");
}
} // namespace
Series entropy_energy_series(const Series &log_partition) {
    finite_series(log_partition);
    if (log_partition.order() < 2 || !(log_partition.c[0] > 0) || !(log_partition.c[2] > 0))
        throw std::invalid_argument("entropy continuation needs logZ through order two, positive entropy and variance");
    Series energy = (-Real(1)) * log_partition.derivative();
    energy.c[0] = 0;
    return reversion(energy).integral(log_partition.c[0]);
}
Series entropy_regularizer(const Series &log_partition, Real ground_energy, Real alpha,
                           EntropyRegularization method) {
    auto [p, q] = powers(alpha, method);
    Series entropy = entropy_energy_series(log_partition);
    const Real width = -log_partition.c[1] - ground_energy;
    if (!(width > 0) || !std::isfinite(width) || !std::isfinite(ground_energy))
        throw std::invalid_argument("ground energy must be finite and below the infinite-temperature energy");
    Real scale = 1;
    for (std::size_t n = 0; n <= entropy.order(); ++n) {
        entropy.c[n] *= scale / log_partition.c[0];
        scale *= width;
    }
    entropy.c[0] = 1;
    Series distance(entropy.order(), 1);
    distance.c[1] = 1;
    Series regularizer = power(entropy, p) / power(distance, q);
    finite_series(regularizer);
    regularizer.c[0] = 1;
    return regularizer;
}
EntropyContinuation entropy_pade(const Series &log_partition, Real ground_energy, Real alpha,
                                 std::size_t numerator_order, std::size_t denominator_order,
                                 EntropyRegularization method) {
    auto [p, q] = powers(alpha, method);
    auto series = entropy_regularizer(log_partition, ground_energy, alpha, method);
    EntropyContinuation out;
    out.regularizer = pade(series, numerator_order, denominator_order);
    out.regularizer_series = std::move(series);
    out.ground_energy = ground_energy;
    out.infinite_temperature_energy = -log_partition.c[1];
    out.infinite_temperature_entropy = log_partition.c[0];
    out.alpha = alpha;
    out.entropy_power = p;
    out.energy_power = q;
    out.method = method;
    return out;
}
EntropyPoint EntropyContinuation::evaluate_energy(Real energy) const {
    const Real width = infinite_temperature_energy - ground_energy;
    if (!std::isfinite(energy) || !(energy > ground_energy && energy < infinite_temperature_energy))
        throw std::domain_error("entropy evaluation requires energy strictly between e0 and e_infinity");
    check_interval(regularizer);
    const Real y = (energy - infinite_temperature_energy) / width, delta = 1 + y;
    const auto p = polynomial_jet(regularizer.numerator, y);
    const auto q = polynomial_jet(regularizer.denominator, y);
    const Real r = p[0] / q[0];
    if (!(r > 0) || !std::isfinite(r))
        throw std::domain_error("entropy regularizer is not positive and finite");
    const Real log_first = p[1] / p[0] - q[1] / q[0];
    const Real log_second = p[2] / p[0] - std::pow(p[1] / p[0], 2) -
                            q[2] / q[0] + std::pow(q[1] / q[0], 2);
    const Real slope = (energy_power / delta + log_first) / entropy_power;
    const Real curvature = slope * slope +
                           (-energy_power / (delta * delta) + log_second) / entropy_power;
    const Real entropy = infinite_temperature_entropy *
                         std::exp((energy_power * std::log(delta) + std::log(r)) / entropy_power);
    if (!(entropy > 0 && entropy <= infinite_temperature_entropy * (1 + 1e-12L)) ||
        !(slope > 0) || !(curvature < 0))
        throw std::domain_error("entropy continuation violates entropy, temperature or concavity constraints");
    EntropyPoint out;
    out.energy = energy;
    out.entropy = entropy;
    out.temperature = width / (entropy * slope);
    out.heat_capacity = -entropy * slope * slope / curvature;
    out.free_energy = energy - out.temperature * entropy;
    for (Real value : {out.entropy, out.temperature, out.heat_capacity, out.free_energy})
        if (!std::isfinite(value))
            throw std::domain_error("entropy continuation produced a nonfinite thermodynamic value");
    return out;
}
Real EntropyContinuation::low_temperature_amplitude() const {
    check_interval(regularizer);
    const Real width = infinite_temperature_energy - ground_energy;
    const Real b = infinite_temperature_entropy * std::pow(regularizer.evaluate(-1), 1 / entropy_power) /
                   std::pow(width, alpha / (alpha + 1));
    const Real amplitude = std::pow(alpha * b, alpha + 1) / std::pow(alpha + 1, alpha);
    if (!(amplitude > 0) || !std::isfinite(amplitude))
        throw std::domain_error("invalid entropy low-temperature amplitude");
    return amplitude;
}
} // namespace glc
