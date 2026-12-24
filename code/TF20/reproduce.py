import json
import glc
import numpy as np
from math import sqrt

data = {}
# A triangular or square Ising model of the active stabilizers.
for name, second, field, exchange, order in [("z",[.5,sqrt(3)/2],1,-4,5), ("y",[.5,sqrt(3)/2],2,4,5)]:
    cell = glc.unit_cell([1,0],second)
    cell.add_site([0,0])
    m = glc.model(cell, spin=.5, field=[0,0,field])
    m.add_exchange(glc.neighbours(cell),[[exchange,0,0],[0,0,0],[0,0,0]])
    c = glc.ising(m, axes=[[0,0,1]], order=order, algorithm="sites",
                  symmetry=True, arithmetic="rational")
    if name != "y":
        c.add_excitations()
    r = c.run(threads=1)
    data[name] = {"energy": r.energy_per_cell.coefficients_text}
    if name != "y":
        data[name]["gap"] = r.band_series([0,0]).coefficients_text
# Eq. (8). One reversed y spin leaves just the three incident faces active.
# Label the states by the subset of these mutually commuting face flips.
states = range(8)
cost = [1,5,9,9]  # Numbers of reversed spins for 0, 1, 2 or 3 active flips.
h0 = np.diag([cost[i.bit_count()] for i in states])
v = [[-2*int((i^j).bit_count()==1) for j in states] for i in states]
m = glc.model()
m.add_local(h0, {"unit":np.eye(8)}, v=v)
c = glc.local_product(m, order=16)
data["polarized"] = c.run(threads=1).energy_per_cell.coefficients
# Triangular dual lattice with w pseudospins around the cylinder.
# The signs around a hexagon multiply to X_p=+1 or Y_p=-1, respectively.
for name, w, n in [('x', 6, 4), ('y', 6, 4)]:
    field = 1 if name == "x" else 2
    down = -1 if name == "x" else 1
    operators = {}
    for i in range(w):
        for label, mask in [("s",1<<i), ("p",(1<<i) + (1<<((i+1)%w)))]:
            operators[label+str(i)] = np.eye(1<<w)[np.arange(1<<w)^mask]
    h0 = np.diag([field*(i.bit_count()-w/2) for i in range(1<<w)])
    m = glc.model()
    a = m.add_local(h0, operators)
    for i in range(w):
        m.add_product(a, "p"+str(i), a, "s"+str(i), [1], -1)
        m.add_product(a, "s"+str((i+1)%w), a, "p"+str(i), [1], down)
    c = glc.local_product(m, order=n, wave_storage="sparse")
    c.add_excitations()
    r = c.run(threads=1)
    data[f"{name}_{w}"] = [r.energy_per_cell.coefficients, r.branches([0])]
# Triangular dual lattice with w pseudospins around the cylinder.
# The signs around a hexagon multiply to X_p=+1 or Y_p=-1, respectively.
for name, w, n in [('x', 7, 6), ('y', 7, 6)]:
    field = 1 if name == "x" else 2
    down = -1 if name == "x" else 1
    operators = {}
    for i in range(w):
        for label, mask in [("s",1<<i), ("p",(1<<i) + (1<<((i+1)%w)))]:
            operators[label+str(i)] = np.eye(1<<w)[np.arange(1<<w)^mask]
    h0 = np.diag([field*(i.bit_count()-w/2) for i in range(1<<w)])
    m = glc.model()
    a = m.add_local(h0, operators)
    for i in range(w):
        m.add_product(a, "p"+str(i), a, "s"+str(i), [1], -1)
        m.add_product(a, "s"+str((i+1)%w), a, "p"+str(i), [1], down)
    c = glc.local_product(m, order=n)

    r = c.run(threads=1)
    data[f"{name}_{w}"] = [r.energy_per_cell.coefficients]

with open("result.json","w") as f:
    json.dump(data, f, default=str, allow_nan=False)
