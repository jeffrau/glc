"""Alternating chain, Eqs. (30), (34) (60), (75), (79). One polarization per dimer."""
import json
import glc

cell = glc.unit_cell([1])
a,b = cell.add_site([0]),cell.add_site([.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(a,b,[0],1)
model.add_exchange(b,a,[1],1)
q = [[i/16] for i in range(17)]  # K from 0 to 2π, basis separation a = 1/2.
calc = glc.local_product(model, blocks=[[a,b]], order=3)
calc.add_two_particle(momenta=q)
calc.add_dynamical_structure_factor({"z":glc.spin("z")})
calc.add_static_structure_factor({"z":glc.spin("z")}, momenta=q)
r = calc.run(threads=1)

# First-order pair Hamiltonian, linear transition amplitudes. The intensity starts at λ².
momenta = [[.45],[.475],[.5]]
pairs = [r.pair_spectrum(momenta, cutoff=n, mesh=80, order=1) for n in (18,24)]
with open("result.json", "w") as f:
    json.dump(dict(chain=r.to_dict(),pairs=pairs), f, allow_nan=False)
