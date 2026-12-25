"""Shiroishi and Takahashi, Phys. Rev. Lett. 89, 117201 (2002). Uniform spin-1/2 chain.

    H = -J Σ_j (S_j·S_{j+1} - 1/4) - 2h Σ_j Sᶻ_j,  Eq. (1), antiferromagnetic for J < 0.
High-temperature series at h = 0, per spin and for J = -1: the heat capacity through β³² and
the susceptibility through β²⁶. The tables of the paper go to (J/T)⁵¹. The constant 1/4 is left
out, since neither quantity depends on it.
"""
import json
import glc

J = -1

cell = glc.unit_cell([1])
a = cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, a, [1], -J)

# Order 32 contains the open chain of 17 spins. Its largest matrices take 18 GiB, more than the
# default limit of 8 GiB, which all threads share.
calc = glc.high_temperature(model, order=32, symmetry=True,
                            limits={"max_local_workspace_bytes": 20*1024**3})
C = calc.run(threads=1).heat_capacity()

# χ enters log Z as βχh²/2, so χ through β²⁶ takes order 27.
calc = glc.high_temperature(model, order=27, symmetry=True)
calc.add_observable("Sz", glc.spin("z"))
chi = calc.run(threads=4).susceptibility("Sz")

with open("result.json", "w") as f:
    json.dump({"C": C.coefficients, "chi": chi.coefficients}, f)
