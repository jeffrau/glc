"""XXZ chain in a field. Compute bound pairs and continuum edges."""
from fractions import Fraction

import glc

cfg = {
    "model": {
        "name": "Ferromagnetic XXZ chain",
        "dimension": 1,
        "field": [0, 0, 2],
        "sites": [{"spin": Fraction(1, 2)}],
        "bonds": [{"a": 0, "b": 0, "delta": [1],
                   "J": [[-.5, 0, 0], [0, -.5, 0], [0, 0, -1]]}],
    },
    "expansion": {"kind": "high_field", "two_particle": True, "momenta": []},
}
result = glc.run(cfg, order=4)
print("Order", result.order)
print("K/(2*pi)    lower edge    upper edge    bound energy")
for p in result.pair_spectrum([[i/16] for i in range(9)], at=1, cutoff=48):
    low, high = p["continuum"][0]
    bound = p.bound_states
    energy = f"{bound[0].energy:.8f}" if bound else "unresolved"
    print(f"{p['q'][0]:.4f}      {low:.8f}    {high:.8f}    {energy}")
