"""Copper nitrate. Test the ideal alternating chain in the paper's kd and Q·ρ variables."""
import json
import glc

cell = glc.unit_cell([1])
a,b = cell.add_site([0]),cell.add_site([1/3])  # Choose Q·ρ = kd/3 to test both sine terms.
model = glc.model(cell, spin=0.5)
model.add_exchange(a,b,[0],1)
model.add_exchange(b,a,[1],1)
# Step through three Brillouin zones. Q·ρ gains 2π/3 on each revisit to the same kd.
grid = [[i/16] for i in range(48)]
calc = glc.local_product(model, blocks=[[a,b]], order=4)
calc.add_excitations(momenta=grid)
calc.add_dynamical_structure_factor({"z":glc.spin("z")})
r = calc.run(threads=1)
one = [r.one_particle_weight("z", momentum=k).coefficients for k in grid]

q = [[.45],[.475],[.5],[.525],[.55],[1.5]]
calc = glc.local_product(model, blocks=[[a,b]], order=2)
calc.add_two_particle(momenta=q)
calc.add_dynamical_structure_factor({"z":glc.spin("z")})
r = calc.run(threads=1)

# α = 1 here reads the slope of the first-order pair problem around the flat energy 2.
first = r.pair_spectrum(q, cutoff=24, mesh=80, order=1)
# The binding energy at 3π through α² needs the small positive coupling limit.
binding = []
for n in (6,8,10):
    for k in range(5,10):
        p = r.pair_spectrum([[1.5]], cutoff=n, mesh=32, at=2**-k, order=2)[0]
        binding.append([n,2**-k,p["continuum"],p["response"]["groups"][:2]])

# At kd=3.9π choose Q·ρ=2π, the nominal interference node discussed after Eq. (4).
cell = glc.unit_cell([1])
a,b = cell.add_site([0]),cell.add_site([20/39])
m = glc.model(cell, spin=0.5)
m.add_exchange(a,b,[0],1)
m.add_exchange(b,a,[1],1)
calc = glc.local_product(m, blocks=[[a,b]], order=8)
calc.add_excitations(momenta=[[1.95]])
calc.add_dynamical_structure_factor({"z":glc.spin("z")})
node = calc.run(threads=1).one_particle_weight("z", momentum=[1.95]).coefficients

with open("result.json", "w") as f:
    json.dump(dict(one=one,node=node,first=first,binding=binding,
                   bands=r.band_branches(q)), f, allow_nan=False)
