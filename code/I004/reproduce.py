"""Spin-1 chain with −D(Sᶻ)². Energies in J or, for the large-D series, in |D|."""
import glc
import json

_, _, z = glc.spin_components()
m = glc.model()
a = m.add_spin(1, onsite=z**2)
m.add_exchange(a, a, [1], 1)
# Sparse storage bounds the order-14 wave coefficients. Both ±1 states are retained.
calc = glc.local_product(m, order=14, wave_storage="sparse")
q = [[k/40] for k in range(41)]
calc.add_excitations(momenta=q)
data = {"large": calc.run(threads=5).band_branches(q)}

# Rotate every second site by π about y. The Néel state now has uniform positive z.
def neel(D, order, field=0):
    m = glc.model()
    a = m.add_spin(1, onsite=-D*z**2)
    m.add_exchange(a, a, [1], [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    return glc.ising(m, axes=[[0, 0, 1]], order=order, algorithm="sites", auxiliary_field=field)

for D in (0.3, 0.31, 0.32, 0.33, 0.4, 0.6, 0.7, 0.8, 0.9, 1):
    calc = neel(D, 18)
    calc.add_observable("moment", glc.spin("z"))
    r = calc.run(threads=4)
    data[str(D)] = dict(energy=r.energy.coefficients, moment=r.expectation("moment").coefficients)

# A local Sz = 0 defect preserves the Néel pattern at infinity on both sides.
for D in (0.3, 0.5, 0.7, 0.9, 1):
    calc = neel(D, 14)
    calc.add_excitations()
    r = calc.run(threads=4)
    data[f"defect{D}"] = [r.band_series([k/40]).coefficients
                          for k in (range(-10, 11) if D == 1 else [0])]

calc = neel(0, 14, field=1)  # Eq. (9) removes the auxiliary field at λ = 1.
calc.add_excitations()
data["field"] = calc.run(threads=4).band_series([0]).coefficients

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
