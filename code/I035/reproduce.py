"""Table I of Zheng, Oitmaa and Hamer. Canted Union Jack at α = t = 1."""
import json
from math import sin, cos
import glc

theta = .592
cell = glc.unit_cell([2,0],[0,2],coordinates="cartesian")
A = [cell.add_site(p) for p in ([0,0],[1,1])]
B = [cell.add_site(p) for p in ([1,0],[0,1])]
m = glc.model(cell,spin=.5)
m.add_exchange(glc.neighbours(cell),1)
# Only the A sites have diagonal bonds.
m.add_exchange([b for b in glc.neighbours(cell,shell=2) if b.a in A],1)
axes = [[sin(t),0,-cos(t)] for t in (theta,-theta)]+[[0,0,1]]*2
# The field in Eq. (29) cancels at λ=1.
# Allow the four-site cell to retain its translated one-particle supports.
c = glc.ising(m,axes=axes,order=8,algorithm="sites",symmetry=True,auxiliary_field=1,
              limits=dict(max_clusters=4_000_000))
c.add_excitations()
# Both (π,0) and (0,0) fold to Γ in the four-spin cell.
data = c.run(threads=1).band_branches([[0,0]])

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
