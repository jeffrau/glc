"""Open Heisenberg chains. Surface excess in susceptibility and heat capacity."""
import json
import glc

data = {}
for spin, order in [(0.5, 11), (1, 10)]:
    for n in [0, order - 1]:  # 0 denotes the infinite chain.
        model = glc.model()
        if n:
            sites = [model.add_spin(spin) for _ in range(n)]
            links = [model.cell.bond(a, b, [0]) for a, b in zip(sites, sites[1:])]
            model.add_exchange(links, 1)
        else:
            model.add_spin(spin)
            model.add_exchange(glc.neighbours(model.cell), 1)
        arithmetic = "rational" if spin == 0.5 else "floating"
        calc = glc.high_temperature(model,algorithm="abstract_graphs", order=order, arithmetic=arithmetic)
        calc.add_observable("z", glc.spin("z"))
        result = calc.run(threads=1)
        data[f"{spin},{n}"] = result.to_dict()["series"]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
