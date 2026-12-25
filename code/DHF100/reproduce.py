"""Reigrotzki, Tsunetsugu and Rice, J. Phys.: Condens. Matter 6, 9235 (1994).

Spin-1/2 ladders with two and four legs, Eq. (1) and Eqs. (15)-(17),
    H = J⊥ Σ_rungs S_i·S_j + J Σ_legs S_i·S_j.
With four legs, J⊥ couples legs 1-2 and 3-4 and J⊥' couples legs 2-3. Ground-state energy and
triplet dispersion for J⊥ = 1:
  1. two legs, to third order in J,
  2. four legs with J⊥' = J⊥, to second order in J about rungs of four spins,
  3. four legs, to second order in J and J⊥' together, about pairs of spins.
"""
import json
import glc

def hopping(result, i, j):
    """Hopping between triplet states i and j, by distance in rungs."""
    return [[shift[0], [c.real for c in series]]
            for (a, b, shift), series in result.hopping.items() if (a, b) == (i, j)]

data = {}

# 1. Two legs. The three states of a triplet are equivalent, so the first is enough.
cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(a, a, [1], 1)
model.add_exchange(b, b, [1], 1)
calc = glc.local_product(model, blocks=[[a, b]], order=3)
calc.add_excitations()
result = calc.run()
data["two legs"] = {"energy": result.energy_per_cell.coefficients, "hopping": hopping(result, 0, 0)}

# 2. Four legs. The levels of a rung, Eq. (21), are in order of energy: 0 is the ground state,
# 1-3 the lowest triplet (odd under reflection of the rung), 4-6 the even triplet, 7 a singlet
# and 8-10 the upper odd triplet.
rung = glc.block()
legs = [rung.add_spin(0.5) for _ in range(4)]
for a, b in zip(legs, legs[1:]):
    rung.add_exchange(a, b, 1)
model = glc.model()
site = model.add_site(rung)
for leg in legs:
    model.add_exchange(site[leg], site[leg], [1], 1)
# With both odd triplets kept as excitations, the hopping of the lower one leaves out paths
# through the upper one. compare.py uses this to examine Eq. (23).
for name, levels in {"odd": [1, 2, 3], "even": [4, 5, 6], "both odd": [1, 2, 3, 8, 9, 10]}.items():
    calc = glc.local_product(model, order=2)
    calc.add_excitations(levels=[levels])
    result = calc.run()
    data[name] = {"energy": result.energy_per_cell.coefficients, "hopping": hopping(result, 0, 0)}

# 3. Two coupled ladders, with J⊥' = r J. Three values of r separate the terms J², J J⊥' and J⊥'².
# Both pairs list the outer spin first, so that reflection maps one onto the other.
dimer = glc.block()
outer, inner = dimer.add_spin(0.5), dimer.add_spin(0.5)
dimer.add_exchange(outer, inner, 1)
for r in [-1, 0, 1]:
    model = glc.model()
    left, right = model.add_site(dimer), model.add_site(dimer)
    model.add_exchange(left[inner], right[inner], [0], r)
    for spin in (left[outer], left[inner], right[inner], right[outer]):
        model.add_exchange(spin, spin, [1], 1)
    calc = glc.local_product(model, order=2)
    calc.add_excitations()
    result = calc.run()
    # Triplet states 0-2 are on the left pair and 3-5 on the right pair.
    data[f"r={r}"] = {"energy": result.energy_per_cell.coefficients,
                      "within a ladder": hopping(result, 0, 0),
                      "between ladders": hopping(result, 0, 3)}

with open("result.json", "w") as f:
    json.dump(data, f)
