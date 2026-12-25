"""Singh and Zheng, Phys. Rev. B 59, 9911 (1999). Spin-1/2 chain with alternating
nearest-neighbour exchange J1(1 ± δ) and second-neighbour exchange J2, Eqs. (2)-(5),

    H/[(1 + δ)J1] = Σ_i S_2i·S_2i+1 + λ [Σ_i S_2i-1·S_2i + y Σ_i S_i·S_i+2],
    λ = (1 - δ)/(1 + δ),  y = J2/[(1 - δ)J1].

Triplet gap Δ and antiferromagnetic susceptibility χ in powers of λ about isolated dimers,
without second neighbours, y = 0, and at the critical ratio, y = 0.2411.
"""
import json
import glc

# One strong bond per cell. The fields and momenta below refer to whole dimers, so both
# spins get the same position.
cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0])

data = {}
for name, y in [("0", 0), ("2411", 0.2411)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(b, a, [1], 1)
    for spin in (a, b):
        model.add_exchange(spin, spin, [1], y)

    # The strong bond is the unperturbed part. All other exchange is multiplied by λ.
    # The paper goes to order 11 for the gap and 13 for the susceptibility. Both stop at 11 here.
    calc = glc.local_product(model, blocks=[[a, b]], order=11)
    calc.add_excitations()
    lowest, = calc.run(threads=8).branches([0])
    data[f"gap_{name}"] = lowest.energy.coefficients

    # Response to a field that points up on one spin of every dimer and down on the other.
    calc = glc.local_product(model, blocks=[[a, b]], order=11)
    calc.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=[0])
    data[f"chi_{name}"] = calc.run(threads=8).static_response().susceptibility.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
