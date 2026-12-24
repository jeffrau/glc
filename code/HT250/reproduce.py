"""Square Ising spins σ = 2 Sᶻ. Quenched J/J₁ = 1 or R with probability 1/2, k = 2βJ₁."""
import json
import glc

def thermal(pair=False, coupling=1):
    cell = glc.unit_cell([1,0],[0,1])
    a = cell.add_site([0,0])
    b = cell.add_site([.5,0]) if pair else a
    m = glc.model(cell, spin=.5)
    for delta in ([[0,0]] if pair else [[1,0],[0,1]]):
        m.add_exchange(a,b,delta,[[0,0,0],[0,0,0],[0,0,-2*coupling]])
    # Two source derivatives leave the spin variance through k¹¹.
    c = glc.high_temperature(m, order=13, algorithm="abstract_graphs", arithmetic="rational")
    c.add_observable("M", glc.spin([0,0,2]))
    r = c.run()
    return {"pressure": r.log_partition().coefficients[:12],
            "variance": r.susceptibility("M").coefficients[1:]}

# The single-bond variance minus one supplies each random bond factor.
data = {"square": thermal(), "bonds": {r: thermal(pair=True, coupling=r) for r in (1,2,4,10)}}
with open("result.json", "w") as f:
    json.dump(data, f, default=str, indent=2, allow_nan=False)
