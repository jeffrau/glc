"""FCC XY autocorrelation. Energy, equal-time spin pairs and local frequency moments."""
import glc
import json

cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
cell.add_site([0,0,0])
m = glc.model(cell,spin=.5)
bonds = glc.neighbours(cell)
m.add_exchange(bonds,[[-2,0,0],[0,-2,0],[0,0,0]])

data = {}
for n in (1, 2, 3, 4, 5):
    calc = glc.high_temperature(m, order=8-n, algorithm="abstract_graphs", arithmetic="rational",
                                limits=dict(max_clusters=15000000))
    calc.add_frequency_moments({"x": glc.spin([2,0,0])}, powers=[n])
    r = calc.run(threads=10)
    series = r.frequency_moment_at("x", n, delta=[0,0,0])
    data[str(n)] = list(series.coefficients_text)
# Detailed balance fixes the linear thermal term in M7 from M8 at infinite temperature.
zero = glc.frequency_moments(m, order=8)
zero.add_observable("x", glc.spin([2,0,0]))
m8 = zero.run(threads=1).frequency_correlation("x",delta=[0,0,0]).real[8]
data["7"] = [0, int(m8)/2]
with open("result.json", "w") as f:
    json.dump(data, f)
