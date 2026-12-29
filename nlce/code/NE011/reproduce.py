"""Mallayya, Rigol and De Roeck, Figs. 1, 5 and 9. Hard-core bosons on a chain.

H(t,V) = sum_i [-t K(i,1) + V Z(i,1) - .7 K(i,2) + .7 Z(i,2)],
K(i,d) = b†_i b_{i+d} + h.c., Z(i,d) = (n_i - 1/2)(n_{i+d} - 1/2).
The preparation is exp[-(H(.5,1.5) + 2N)/10]. H0 = H(1,1).
H1 = H0 + g V1, with V1 = sum_i (2 Sx_i - 2 Sy_i Sy_{i+1}).
Open-interval NLCE through 17 sites for the initial state, 16 for the
equilibrium momentum distributions. Periodic chains are separate controls.
"""
import json
import numpy as np
import glc

# The largest projected block has dimension 16,512. Allow up to 38 GiB
# of host workspace and, if available, 20 GiB of device workspace.
limits = dict(nlce_plan_sectors=True, nlce_sector_streaming=True,
              max_local_workspace_bytes=38*2**30, max_device_workspace_bytes=20*2**30)

def thermal(length, betas, *, initial=False, g=0., ring=False, energy_only=False):
    # A rotation to (-z,y,x) makes the conserved spin flip diagonal for g != 0.
    def tensor(x,y,z):
        return np.diag([z,y,x] if g else [x,y,z]).tolist()

    model = glc.model(glc.unit_cell([1], coordinates="fractional"),
                      field=[0,0,-2 if initial else -2*g])
    size = length if ring else 1
    sites = [model.add_spin(.5, [i/size]) for i in range(size)]
    nearest = tensor(-1,-1,1.5) if initial else tensor(-2,-2-2*g,1)
    links = {}
    for d in range(1, 3 if ring else length):
        # Zero exchange declares a longer-distance measurement without changing H.
        J = nearest if d == 1 else tensor(-1.4,-1.4,.7) if d == 2 else tensor(0,0,0)
        links[d] = [model.add_exchange(a, sites[(i+d)%size], [0 if ring else d], J).bond
                    for i,a in enumerate(sites)]
    c = glc.nlce(model, expansion=glc.cells() if ring else glc.rectangles(ordering="area"),
                 order=1 if ring else length, betas=list(betas), arithmetic="double",
                 limits=limits, symmetry=True)
    if not energy_only:
        c.add_expectation("Sz", glc.spin([-1,0,0] if g else "z"))
        if not ring:
            c.add_expectation("K", glc.bond_operator(links[1], tensor(2,2,0)))
            c.add_expectation("zz", glc.bond_operator(links[1], tensor(0,0,1)))
            if g:
                c.add_expectation("X", glc.spin([0,0,2]))
                c.add_expectation("B", glc.bond_operator(links[1], tensor(0,-2,0)))
            for d in range(2,length):
                c.add_expectation(f"K{d}", glc.bond_operator(links[d], tensor(2,2,0)))
    return c.run(threads=1)

def target(preparation, length, g):
    # Number conservation in the initial state kills all creation terms.
    # Remove +2 Sz and account for the change in nearest-neighbour couplings.
    def mean(name):
        return preparation.expectation(name).at_order(length)[0]
    return (preparation.energy.at_order(length)[0] - 2*mean("Sz")
            - ((1+g)*mean("K") + mean("zz"))/2)

def solve(g, targets, beta, length):
    grid = sorted([.01,.02,.04,.08,.16,.32,.64,1.28] +
                  [x+step for x in beta for step in (-1e-6,0,1e-6)])
    r = thermal(length, grid, g=g, energy_only=True)
    e = np.array(r.energy.at_order(length))
    deriv = -np.array(r.heat_capacity().at_order(length))/np.square(grid)
    for j,goal in enumerate(targets):
        i = grid.index(beta[j])
        if not e[0] > goal > e[-1] or deriv[i] >= 0:
            raise ArithmeticError("No high-temperature energy bracket")
        if length == 16 and not e[i-1] > goal > e[i+1]:
            raise ArithmeticError("Unresolved preliminary temperature")
        beta[j] += (goal-e[i])/deriv[i]

def guess(g):
    # Warm start only. Obtain both inverse temperatures independently at 12 sites.
    goal = target(initial,12,g)
    beta = [.07]
    for _ in range(4):
        solve(g,[goal],beta,12)
    small = thermal(12,beta,g=g)
    v = sum(small.expectation(name).at_order(12)[0] for name in ("X","B"))
    beta0 = [.07]
    for _ in range(4):
        solve(0,[goal-g*v],beta0,12)
    return round(float(beta[0]),11), round(float(beta0[0]),11)

def match(g, targets, beta):
    # Match densities after subtraction at 16 sites using dE/dβ = -Cv/β².
    solve(g,targets,beta,16)
    # Evaluate all measured means directly at the converged temperatures.
    grid = [x+step for x in beta for step in (-1e-10,0,1e-10)]
    final = thermal(16, grid, g=g)
    for goal,(lo,mid,hi) in zip(targets, np.reshape(final.energy.at_order(16),(-1,3))):
        if not lo > goal > hi or abs(mid-goal) > 2e-12:
            raise ArithmeticError("Unresolved energy match")
    return final, beta

def moments(r, length, index):
    return dict(n=.5+r.expectation("Sz").at_order(length)[index],
                K=[r.expectation("K" if d==1 else f"K{d}").at_order(length)[index] for d in range(1,length)])

initial = thermal(17, [.1], initial=True)
data = {"open": {n: moments(initial,n,0) for n in range(14,18)},
        "ring": {}, "GE": {}, "GE0": {}}
for n in (16,17,18):
    ring = thermal(n,[.1],initial=True,ring=True)
    data["ring"][n] = dict(n=.5+ring.expectation("Sz").at_order(1)[0])

# Projected equilibrium matches <H0> in the final equilibrium state, Eq. (55).
reference, seeds = [], []
for g in (.12,.03):
    start, start0 = guess(g)
    seeds.append(start0)
    final, beta = match(g,[target(initial,16,g)],[start])
    data["GE"][str(g)] = dict(beta=beta[0], **moments(final,16,1))
    v = sum(final.expectation(name).at_order(16)[1] for name in ("X","B"))
    reference.append(final.energy.at_order(16)[1]-g*v)
projected, beta = match(0,reference,seeds)
for j,g in enumerate((.12,.03)):
    data["GE0"][str(g)] = dict(beta=beta[j], **moments(projected,16,3*j+1))

with open("result.json","w") as f:
    json.dump(data,f,indent=2)
