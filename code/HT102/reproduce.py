"""Ising exchange and field response in the bulk and on connected sets of up to four sites."""
import glc
import json

data = {}
for name,cell in [("chain",glc.unit_cell([1])),
                  ("square",glc.unit_cell([1,0],[0,1])),
                  ("sc",glc.unit_cell([1,0,0],[0,1,0],[0,0,1])),
                  ("bcc",glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1]))]:
    cell.add_site([0,0,0])
    m = glc.model(cell,spin=.5)
    m.add_exchange(glc.neighbours(cell),[[0,0,0],[0,0,0],[0,0,-4]])  # -σz σz
    c = glc.high_temperature(m,algorithm="abstract_graphs",order=5,arithmetic="rational")
    c.add_observable("z",glc.spin([0,0,2]))
    r = c.run(threads=1)
    data[name] = [r.energy.coefficients_text,
                  r.susceptibility("z").coefficients_text]

# All triangle-free connected clusters through four sites.
for name, edges in {"bond":"01", "angle":"01 12", "path":"01 12 23",
                    "star":"01 02 03", "ring":"01 12 23 30"}.items():
    m = glc.model()
    sites = [m.add_spin(.5) for _ in range(1+max(int(c) for c in edges if c.isdigit()))]
    bonds = [m.cell.bond(sites[int(a)], sites[int(b)], [0]) for a,b in edges.split()]
    m.add_exchange(bonds, [[0,0,0],[0,0,0],[0,0,-4]])
    calc = glc.high_temperature(m, order=5, arithmetic="rational", algorithm="abstract_graphs")
    calc.add_observable("z", glc.spin([0,0,2]))
    r = calc.run(threads=1)
    data[name] = [r.energy.coefficients_text, r.susceptibility("z").coefficients_text]

with open("result.json", "w") as f:
    json.dump(data, f)
