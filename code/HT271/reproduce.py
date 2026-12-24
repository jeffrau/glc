"""Spin-½ trimer chain, Eq. (1.1). Susceptibility and heat capacity per spin."""
import json
import glc

# At J₁=1 the triangular grid determines all terms of degree ≤4.
grid = {f"{x},{y}": (1,x,y) for x in range(5) for y in range(5-x)}
grid["test"] = (-2,3,5)  # Independent signed direction.
# Fig. 2 uses units of 20 K.
grid["fig2"] = (-15,14,-3)

data = {}
for key, (j1,j2,j3) in grid.items():
    cell = glc.unit_cell([1])
    a,b,c = [cell.add_site([u]) for u in (0,.35,.65)]
    m = glc.model(cell, spin=.5)
    m.add_exchange(b,c,[0],j2)
    m.add_exchange(a,b,[0],j1)
    m.add_exchange(a,c,[-1],j1)
    m.add_exchange(a,c,[0],j3)
    m.add_exchange(a,b,[-1],j3)
    # Twelve powers of exchange in χ/β need two extra orders for field derivatives.
    # Order 14 requires 2,000,143 clusters before reflection symmetry.
    full = key.startswith("fig")
    calc = glc.high_temperature(m, order=14 if full else 6, symmetry=True,
                              arithmetic="rational", limits={"max_clusters":2100000})
    calc.add_observable("z", glc.spin("z"))
    result = calc.run(threads=5 if full else 1)
    data[key] = {"chi":result.susceptibility("z").coefficients_text,
                 "cv":result.heat_capacity().coefficients_text}
with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
