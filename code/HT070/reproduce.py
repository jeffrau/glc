"""Rushbrooke and Wood, Appendix II. The two cubic lattices."""
import glc
import json

cells = {
    "bcc": glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1]),
    "fcc": glc.unit_cell([0,1,1],[1,0,1],[1,1,0]),
}

data = {}
for name,cell in cells.items():
    cell.add_site([0,0,0])
    for spin in (.5,1,1.5):
        m = glc.model(cell,spin=spin)
        m.add_exchange(glc.neighbours(cell),-2)  # −2J Sᵢ·Sⱼ with J = 1
        # Two field derivatives cost two powers beyond the reduced series.
        # The eighth-order FCC field clusters exceed the default 100,000 cluster limit.
        calc = glc.high_temperature(m,order=8,symmetry=True,limits=dict(max_clusters=1_500_000))
        calc.add_observable("M",glc.spin("z"))
        r = calc.run(threads=1)
        data[f"{name},{spin}"] = r.susceptibility("M").coefficients

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
