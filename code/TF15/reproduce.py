"""Longitudinal Pauli moments for the transverse Ising model, 2J = 1."""
import glc
import json

zz = [[0,0,0], [0,0,0], [0,0,-2]]
probe = glc.spin([0,0,2])
cell = glc.unit_cell([0,.5,.5],[.5,0,.5],[.5,.5,0])
cell.add_site([0,0,0])
data = {}
for alpha in range(1,8):
    m = glc.model(cell,spin=.5,field=[alpha,0,0])
    m.add_exchange(glc.neighbours(cell),zz)
    c = glc.frequency_moments(m,order=12)
    c.add_observable("z",probe)
    r = c.run()
    for i,j,k in [(0,0,0),(2,0,0),(1,1,1),(1,0,0),(1,1,0)]:
        q = [(j+k)/4,(i+k)/4,(i+j)/4]  # Cartesian ka = π(i,j,k)
        data[f"{alpha},{i}{j}{k}"] = r.frequency_moments("z",momentum=q).real[::2]

for alpha in [.5,1,2]:
    m = glc.model()
    a = m.add_spin(.5,field=[alpha,0,0])
    m.add_exchange(a,a,[1],zz)
    c = glc.frequency_moments(m,order=20)
    c.add_observable("z",probe)
    r = c.run()
    data[f"chain{alpha}"] = r.frequency_correlation("z").real[::2]
    data[f"edge{alpha}"] = r.frequency_moments("z",momentum=[.5]).real[::2]

# Edge lists in the order and site numbering of the Appendix.
graphs = ["", "12", "12 23", "12 23 31", "12 23 34", "12 13 14",
          "12 23 34 41", "12 23 31 14", "12 13 14 15", "12 23 14 15",
          "12 23 34 41 13", "12 13 23 34 25", "12 13 23 14 15",
          "12 13 14 15 16", "12 23 34 41 13 15"]
# Additional control for the fourth field power at moment twelve.
graphs.append("12 13 23 14 24 15 25")  # three triangles sharing bond 12
for g,code in enumerate(graphs,1):
    edges = code.split()
    sites = range(1,int(max(code or "1"))+1)
    for mask in range(1<<len(edges)):
        for alpha in range(1,8):
            m = glc.model()
            a = {i:m.add_spin(.5,field=[alpha,0,0]) for i in sites}
            for b,(i,j) in enumerate(edges):
                if mask>>b & 1:
                    m.add_exchange(a[int(i)],a[int(j)],[0],zz)
            c = glc.frequency_moments(m,order=12)
            c.add_observable("z",probe)
            r = c.run()
            data[f"G{g},{mask},{alpha}"] = {
                f"{i}{j}":r.frequency_correlation(("z",a[i]),("z",a[j])).real[::2]
                for i in sites for j in sites if i<=j}

with open("result.json","w") as f:
    json.dump(data,f,indent=2,allow_nan=False)
