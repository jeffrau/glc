"""Irreducible two-spin interaction in the transverse-field Ising chain."""

import glc

cfg = glc.load_example("tfim_chain")
cfg["expansion"].update(two_particle=True, momenta=[])
result = glc.run(cfg, order=6, threads=1)

# A spin hops across its neighbor from {1,2} to {0,1}.
pair = (0, 0, (1, 0, 0))
key = pair, pair, (1, 0, 0)
v = result.two_particle.interaction.get(key, (0j,) * (result.order + 1))
print("Neighboring pair transfer through order", result.order)
for n, coefficient in enumerate(v):
    print(n, coefficient)
