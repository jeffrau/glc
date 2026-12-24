"""Perk–Schultz chain, Eqs. (2.6)–(2.7). Expand log Z per site at fixed potentials."""
import json
from math import cosh, sqrt
import glc

data = {}
# For two colours the directed diagonal term telescopes. Drop the scalar Δ/2.
for delta in (0, 0.5, 1, 1.5, -1):
    for h in (0, 0.5, 1):
        model = glc.model(field=[0, 0, int(2*h)])  # μ = (h, −h)
        model.add_spin(0.5)
        model.add_exchange(glc.neighbours(model.cell), [[2, 0, 0], [0, 2, 0], [0, 0, int(2*delta)]])
        calc = glc.high_temperature(model, order=10, arithmetic="rational")
        data[f"{delta},{h}"] = calc.run(threads=1).log_partition().coefficients_text

# A colour basis retains both the directed diagonal term and each swap.
def colours(d, delta, J, mu):
    indices = range(d)
    E = {(a, b): f"E{a}{b}" for a in indices for b in indices}
    operators = {name: [[int(i == a and j == b) for j in indices] for i in indices]
                 for (a, b), name in E.items()}
    onsite = [[-mu if i == j == 0 else 0 for j in indices] for i in indices]
    model = glc.model()
    site = model.add_site(glc.local_space(onsite, operators), [0])
    s = sqrt(delta**2 - 1)  # sinh η for real nonnegative η
    for a, b in E:
        diagonal = delta if a == b else (s if a > b else -s)
        if diagonal:
            model.add_product(site, E[a, a], site, E[b, b], [1], J*diagonal)
        if a != b:
            model.add_product(site, E[b, a], site, E[a, b], [1], J)
    result = glc.high_temperature(model, order=3).run(threads=1)
    return result.log_partition(per="cell").coefficients

for d in (3, 4, 5):
    data[f"d{d}"] = colours(d, 1.25, 1, 0)

# Fig. 4 couplings. Two extra real Δ values allow a check of the continuation to Δ = 1/2.
data["four"] = [[x, colours(4, x, 0.48, 6.75)] for x in (1, cosh(1), cosh(1.5), 1.25, 2)]
with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
