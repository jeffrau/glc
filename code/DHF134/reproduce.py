"""Verkholyak and Strečka, Phys. Rev. B 103, 184415 (2021). Trimerized spin-1/2 chain, Eq. (1),

    H = Σ_i [J1 s_{1,i}·s_{2,i} + J2 (s_{2,i}·s_{3,i} + s_{3,i}·s_{1,i+1}) - h Σ_m sᶻ_{m,i}].
Expansion in J2 about isolated dimers (1,2) and single spins (3), with J1 = 1: the fields at
which the magnetization plateaux begin and end, and the susceptibility and specific heat at
fixed temperature.
"""
import json
import glc

def chain(J2, h=0):
    model = glc.model(field=[0, 0, h])
    s1, s2, s3 = [model.add_spin(0.5) for _ in range(3)]
    J1 = model.add_exchange(s1, s2, [0], 1)
    model.add_exchange(s2, s3, [0], J2)
    model.add_exchange(s3, s1, [1], J2)
    return model, [s1, s2, s3], J1

# Each critical field is where a gap closes, approached from inside a plateau. The lowest
# excitation has its minimum at k = π and depends on the field only through ±h.
gaps = {}
for name, h in [("lower", 0.25),        # 1/3 plateau, one single spin reversed
                ("upper", 0.75),        # 1/3 plateau, one dimer singlet made a triplet
                ("saturation", 2.25)]:  # saturated, one dimer made a singlet
    model, cell, J1 = chain(1, h)
    # Only J1 and the field are unperturbed, so the series is in J2.
    calc = glc.local_product(model, blocks=[cell], strong=[J1], order=2)
    calc.add_excitations()
    at_pi = calc.run().band_branches([[1/2]])[0]  # k/2π
    gaps[name] = {"h": h, "gap": at_pi["branches"][0]["energy"]}

# Thermodynamics at h = 0. A term of first order in J2 joins at most two cells, so clusters
# of one and two cells are enough. Small J2 of both signs give the derivative at J2 = 0.
betas = [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8]
step = 0.00025
thermal = []
for J2 in [-2*step, -step, 0, step, 2*step]:
    model, cell, J1 = chain(J2)
    calc = glc.nlce(model, expansion=glc.cells(), order=2, betas=betas)
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run()
    thermal.append({"J2": J2, "chi": result.susceptibility("Sz").at_order(2),  # per spin
                    "C": result.heat_capacity(per="cell").at_order(2)})

with open("result.json", "w") as f:
    json.dump({"gaps": gaps, "betas": betas, "thermal": thermal}, f)
