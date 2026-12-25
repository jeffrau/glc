"""Chen, Wang and Wang, cond-mat/0609269. Frustrated ladder of spins 1/2 (s) and 1 (S), Eqs. (1)-(5),

    H = Σ_i [J⊥ s_i·S_i + J1 s_i·s_{i+1} + J2 S_i·S_{i+1} + J× s_i·S_{i+1} + J×' S_i·s_{i+1}].
Each rung alone has a doublet ground state with total spin 1/2. Ground-state energy to second
order in the couplings between rungs, with all doublets parallel (the ferrimagnetic state).
"""
import json
import glc

# A weak field makes the state with every doublet up the unique ground state of the rungs.
# The couplings conserve the total Sᶻ, so the field only adds the Zeeman energy -h/2 per rung.
h = 0.125

# a, b, c, d stand for J1, J2, J×, J×' in units of J⊥. Each run switches on one or two of
# them with value 1, which is enough to separate all terms of second degree.
energy = {}
for couplings in ["a", "b", "c", "d", "ab", "ac", "ad", "bc", "bd", "cd"]:
    a, b, c, d = [int(name in couplings) for name in "abcd"]
    model = glc.model(field=[0, 0, h])
    s, S = model.add_spin(1/2, [0]), model.add_spin(1, [1/2])
    model.add_exchange(s, S, [0], 1)  # J⊥
    model.add_exchange(s, s, [1], a)
    model.add_exchange(S, S, [1], b)
    model.add_exchange(s, S, [1], c)
    model.add_exchange(S, s, [1], d)
    calc = glc.local_product(model, blocks=[[s, S]], order=2)
    energy[couplings] = calc.run().energy_per_cell.coefficients

with open("result.json", "w") as f:
    json.dump({"field": h, "energy": energy}, f)
