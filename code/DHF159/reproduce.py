"""Near the fully frustrated ladder. δ is the missing fraction of diagonal exchange."""
import json
import glc

rung = glc.block()
a, b = rung.add_spin(0.5, [0]), rung.add_spin(0.5, [0])
rung.add_exchange(a, b, 1)
data = []
for delta in (0, 1 / 16, 1 / 8, 1 / 4):
    model = glc.model()
    site = model.add_site(rung)
    for s, t in [(a, b), (b, a)]:
        model.add_exchange(site[s], site[s], [1], 1)
        model.add_exchange(site[s], site[t], [1], 1 - delta)
    # First order in both weak exchanges keeps δJ²/Jleg and excludes δJ²/Jrung.
    calc = glc.local_product(model, order=1)
    calc.add_two_particle()
    result = calc.run(threads=1)
    q = [[0], [0.25], [0.5]]
    pairs = [
        result.pair_bound_series(q, cutoff=24, mesh=24, flavor_exchange=sign)
        for sign in ("symmetric", "antisymmetric")
    ]  # S=0,2 and S=1
    data.append([delta, result.band_branches(q), pairs])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
