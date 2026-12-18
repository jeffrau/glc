"""Exact synthetic gapless thermodynamics; an algebra test, not a spin model."""
import glc
logz = glc.Series([1,0,.5,0,-1/8,0,1/16,0,-5/128], variable="beta")
fit = glc.entropy_pade(logz, ground_energy=-1, alpha=1, numerator_order=1, denominator_order=0)
for energy in [-.95,-.8,-.5,-.2]:
    point = fit.evaluate_energy(energy)
    print(f"e={point.energy:.6f}, T={point.temperature:.6f}, C={point.heat_capacity:.6f}, s={point.entropy:.6f}")
print("Predicted C/T as T tends to zero:", fit.low_temperature_amplitude())
