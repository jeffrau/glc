#pragma once
#include "glc/pade.hpp"
namespace glc {
enum class EntropyRegularization { OriginalPower, FractionalPower };
// Coefficients of s(e_infinity + u), preserving the input logZ order.
Series entropy_energy_series(const Series &log_partition);
// Normalized regularizer in y=(e-e_infinity)/(e_infinity-e0), with R(0)=1.
Series entropy_regularizer(const Series &log_partition, Real ground_energy, Real alpha,
                           EntropyRegularization = EntropyRegularization::OriginalPower);
struct EntropyPoint {
    Real energy = 0, entropy = 0, temperature = 0, heat_capacity = 0, free_energy = 0;
};
struct EntropyContinuation {
    Pade regularizer;
    Series regularizer_series;
    Real ground_energy = 0, infinite_temperature_energy = 0, infinite_temperature_entropy = 0;
    Real alpha = 0, entropy_power = 0, energy_power = 0;
    EntropyRegularization method = EntropyRegularization::OriginalPower;
    // Checks numerical poles/zeros over the energy interval and local physical
    // derivatives. A separate interval audit is required for global concavity.
    EntropyPoint evaluate_energy(Real energy) const;
    Real low_temperature_amplitude() const;
};
// Assumes zero residual entropy and C~A T^alpha, alpha>0; e0 is independent input.
EntropyContinuation entropy_pade(const Series &log_partition, Real ground_energy, Real alpha,
                                 std::size_t numerator_order, std::size_t denominator_order,
                                 EntropyRegularization = EntropyRegularization::OriginalPower);
} // namespace glc
