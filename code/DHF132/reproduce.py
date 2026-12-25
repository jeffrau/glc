"""Arlego et al., Phys. Rev. B 70, 014436 (2004). Two-leg spin-1/2 ladder with bond impurities,

    H = Σ_l [JR S_{l,1}·S_{l,2} + JL (S_{l,1}·S_{l+1,1} + S_{l,2}·S_{l+1,2})] + impurities,
where an impurity changes one rung by δJR or one leg bond by δJL, Eqs. (1)-(4). The paper works
to first order in JL, δJR and δJL about isolated rungs with JR = 1. Here are the triplet levels
of isolated impurities, and the density of states with one rung in ten modified.
"""
import json
import numpy as np
import glc

# Isolated impurities, with JL = 1/8. The impurity is repeated every 24 rungs. Its level
# lies outside the band, so its wave function decays before it reaches the next copy.
N = 24
JL = 1/8
impurities = [  # name, number of modified neighbouring rungs, δJR, δJL on one leg bond
    ("one rung", 1, 0.375, 0), ("one rung", 1, -0.375, 0),
    ("two rungs", 2, 0.375, 0), ("two rungs", 2, -0.375, 0), ("two rungs", 2, 0.0625, 0),
    ("one leg bond", 0, 0, 0.75)]
levels = []
for name, modified, dJR, dJL in impurities:
    model = glc.model()
    rungs = [[model.add_spin(0.5), model.add_spin(0.5)] for _ in range(N)]
    unperturbed = {}
    for l, (a, b) in enumerate(rungs):
        rung = model.add_exchange(a, b, [0], 1 + (dJR if l < modified else 0))
        # Every rung has JR = 1 in the unperturbed problem. The rest is expanded with JL.
        unperturbed[rung] = 1
        c, d = rungs[(l + 1) % N]
        cell = [1] if l == N - 1 else [0]
        model.add_exchange(a, c, cell, JL + (dJL if l == 0 else 0))
        model.add_exchange(b, d, cell, JL)
    calc = glc.local_product(model, blocks=rungs, reference_exchanges=unperturbed, order=1)
    calc.add_excitations()
    # First-order energies of the 24 triplet states, with periodic and antiperiodic ends.
    points = calc.run().band_branches([[0], [1/2]])
    levels.append({"impurity": name, "dJR": dJR, "dJL": dJL, "energies":
                   [[branch["energy"][1] for branch in point["branches"]] for point in points]})

def ladder(modified, JL):
    """A periodic ladder. A modified rung has δJR = -0.1. Every rung has JR = 1 at order zero."""
    model = glc.model()
    rungs = [[model.add_spin(0.5), model.add_spin(0.5)] for _ in modified]
    unperturbed = {}
    for l, (a, b) in enumerate(rungs):
        unperturbed[model.add_exchange(a, b, [0], 0.9 if modified[l] else 1)] = 1
        cell = [1] if l == len(rungs) - 1 else [0]
        for i, j in zip(rungs[l], rungs[(l + 1) % len(rungs)]):
            model.add_exchange(i, j, cell, JL)
    calc = glc.local_product(model, blocks=rungs, reference_exchanges=unperturbed, order=1)
    calc.add_excitations()
    return calc.run()

def energies(result, momenta):
    """Triplet energies through first order at each momentum."""
    return [[sum(branch["energy"]) for branch in point["branches"]]
            for point in result.band_branches([[k] for k in momenta])]

# The band of the clean ladder at JL = 0.1, at k = 0 and π.
clean = energies(ladder([False], 0.1), [0, 1/2])

# Fig. 6: density of states with JL = 0.1 and every tenth rung modified on average, from 1,000
# random ladders of 40 rungs, repeated periodically. The figure lies below the clean band, so its
# states are bound to impurities. At momentum π/2 the leading effect of the copies vanishes.
# Bins of width 0.001 are typical of the paper. The impurity clusters (101) and (111), peak j in
# the figure, have a level at exactly 0.875, the edge of two bins, unless another impurity is near
# enough to shift it. That happens up to 16 rungs away, so shorter ladders give wrong weights in
# these two bins. The small shift of the edges puts the exact level in the lower bin. The paper
# does not say where it goes. With the opposite shift about 0.3 would move to the upper bin.
edges = np.arange(813, 901)/1000 + 1e-11
rng = np.random.default_rng(132)
density = []
for _ in range(1000):
    E, = energies(ladder(rng.random(40) < 0.1, 0.1), [1/4])
    density.append(np.histogram(E, edges)[0] / (40 * 0.001))  # per rung and energy
density = np.array(density)
error = density.std(axis=0, ddof=1)/np.sqrt(len(density))

with open("result.json", "w") as f:
    json.dump({"levels": levels, "clean": clean, "bins": [(k + 0.5)/1000 for k in range(813, 900)],
               "density": density.mean(axis=0).tolist(), "error": error.tolist()}, f)
