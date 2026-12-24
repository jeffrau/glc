"""Composite spin chain, Eq. (2). One cell contains two physical spin-1 sites."""
import json
import glc

settings = {f"Delta={D}": (1, D, 0, 0, 0, 0) for D in (-1, 0.5, 1, 1.5)}
# J, Δ, J₀, g, d, h. F1a, F1b and F3 use the corresponding figure parameters.
settings.update({
    "F1a": (1, -0.3, 1, 0.5, -0.35, 0),
    "F1b": (1, 1, -1, -0.5, 0, 0),
    "F3": (1, 1, -1, -0.5, 0, 1),
    "A": (1/2, -3/4, 1/4, 1/4, 1/8, 3/8),
    "B": (-3/4, 5/4, -1/4, -1/8, 1/4, 1/2),
})

_, _, z = glc.spin_components()
data = {}
for name, (J, D, J0, g, d, h) in settings.items():
    model = glc.model()
    # Expand g(σ + τ)² + d(σᶻ + τᶻ)² − 2J₀ on each rung.
    onsite = d*z**2 - h*z + 2*g - J0
    a, b = [model.add_spin(1, [x], onsite=onsite) for x in (0, 0.5)]
    if g or d:
        model.add_exchange(a, b, [0], [[2*g, 0, 0], [0, 2*g, 0], [0, 0, 2*(g+d)]])

    links = [model.cell.bond(i, j, [1]) for i in (a, b) for j in (a, b)]
    model.add_exchange(links, [[J, 0, 0], [0, J, 0], [0, 0, J*D]])
    calc = glc.high_temperature(model, order=7)  # W = −log Z / β through β⁶.
    data[name] = calc.run(threads=2).log_partition(per="cell").coefficients

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
