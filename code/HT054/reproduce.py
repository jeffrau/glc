"""FCC XXZ, Eqs. (6)–(7). Vary η so the degree-six polynomial is determined."""
import glc
import json

cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
cell.add_site([0,0,0])
data = {}
for i in range(-3,4):
    # The zz coupling is −2η with η = i/2.
    m = glc.model(cell,spin=.5)
    m.add_exchange(glc.neighbours(cell),[[-2,0,0],[0,-2,0],[0,0,-i]])
    log = glc.high_temperature(m,order=6,arithmetic="rational",symmetry=True)
    # Translated FCC covariance exceeds 100,000 clusters even at order five.
    eq = glc.high_temperature(m,order=5,symmetry=True,limits=dict(max_clusters=1_500_000))
    eq.add_static_structure_factor({"x":glc.spin([2,0,0])})  # Y is the equal-time fluctuation
    data[str(i)] = [log.run(threads=1).log_partition().coefficients_text,
                    eq.run(threads=1).variance("x").coefficients]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
