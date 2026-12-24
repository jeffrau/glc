"""Square J₁-J₂ band states near the Ising degeneracy in Fig. 6."""
import glc
import json

data = {}
for k in (1,2,3,4,None):  # None denotes the infinitely wide collinear band.
    width = 2*k if k else 1
    cell = glc.unit_cell([width,0],[0,2],coordinates="cartesian")
    axes = []
    for x in range(width):
        for row in range(2):
            cell.add_site([x,row])
            sign = (-1)**(row + (x//k if k else 0))
            axes.append([0,0,sign])
    # At exactly y = 1/2 all patterns minimize the classical energy.
    diagonal = list(glc.neighbours(cell, shell=2))
    m = glc.model(cell, spin=.5)
    m.add_exchange(glc.neighbours(cell), 1)
    m.add_exchange(diagonal, .5)
    c = glc.ising(m, axes=axes, order=3, algorithm="sites", symmetry=True)
    # Differentiate the diagonal exchange on this fixed Ising branch.
    slope = sum(axes[b.a.index][2]*axes[b.b.index][2] for b in diagonal)/(4*len(axes))
    data[str(k or "inf")] = [slope, c.run(threads=1).energy.coefficients]

# For Figs. 2–3 rotate the two sublattices about y to a common local z axis.
cell = glc.unit_cell([1,0],[0,1])
a = cell.add_site([0,0])
for phase, y, n in [('stripe', 0.7, 9)]:
    m = glc.model(cell, spin=.5)
    for step in ([0,1],[1,0],[1,1],[1,-1]):
        z = (-1)**(step[1] if phase=="stripe" else sum(step))
        v = y if all(step) else 1
        m.add_exchange(a,a,step,[[z*v,0,0],[0,v,0],[0,0,z*v]])
    calc = glc.ising(m, order=n, algorithm="sites", axes=[[0,0,1]], symmetry=True,
                     limits=dict(max_clusters=12_000_000))
    calc.add_observable("M", glc.spin("z"))
    r = calc.run(threads=1)
    data[phase] = [r.energy.coefficients,r.expectation("M").coefficients]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
