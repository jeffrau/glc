"""Frustrated ladder in Eq. (2), then the dilute domain-wall limit of Appendix E."""
import json
import glc

J = 5 / 8
segments = []
# The two edge choices select the same +ss+ configuration in Appendix B.
settings = [(n, 0.4, 1) for n in (2, 3, 4)] + [(3, 0.52, 1), (4, 1.2, 0.8), (4, 1.3, 0.9)]
for n, field, edge in settings:
    model = glc.model(field=[0, 0, field])
    rungs = [[model.add_spin(0.5, [0]) for leg in range(2)] for i in range(n)]
    reference = {}
    for i, (a, b) in enumerate(rungs):
        model.add_exchange(a, b, [0], edge if i in (0, n-1) else 1)
        if i == 0:
            continue
        # In the spinon sector isolate the central pair in Eq. (B2).
        for u, left in enumerate(rungs[i-1]):
            for v, right in enumerate(rungs[i]):
                slope = (0.5 if u == v else -0.5) if edge == 1 or i == 2 else 0
                bond = model.add_exchange(left, right, [0], J + slope)
                if slope:
                    reference[bond] = J
    calc = glc.local_product(model, blocks=[sum(rungs, [])], order=2,
                             reference_exchanges=reference)
    if edge == 1:
        calc.add_excitations()
    result = calc.run(threads=1)
    modes = result.band_branches([[0]])[0]["branches"] if edge == 1 else []
    segments.append(dict(n=n, field=field, edge=edge,
                         energy=result.energy_per_cell.coefficients,
                         modes=[m["energy"] for m in modes]))

# Eq. (E4) at zero wall density. Set the longitudinal exchange to one.
chain = glc.model()
up = chain.add_spin(0.5, [0])
down = chain.add_spin(0.5, [0.5])
chain.add_exchange(up, down, [0], 1)
chain.add_exchange(down, up, [1], 1)
envelope = []
for site in (up, down):
    order = glc.ising(chain, axes=[[0, 0, 1], [0, 0, -1]], order=2)
    order.add_observable("z", glc.spin("z", site=site))
    state = order.run(threads=1)
    envelope.append(state.expectation("z", per="cell").coefficients)

with open("result.json", "w") as output:
    json.dump(dict(ladder=segments, moments=envelope), output, indent=2, allow_nan=False)
