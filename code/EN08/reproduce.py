"""Figs. .4–.7. Thermal Gibbs states on the open intervals in the site expansion."""
import glc
import json
import numpy as np

# In the Ising model a uniform spin rotation exchanges the field and bond axes.
P = np.real(glc.spin_tensor(spin=.5, rank=1, q=1))
X = (P + P.T)/2
Z = (P @ P.T - P.T @ P)/2

def sectors(charge):
    return [np.flatnonzero(charge == q) for q in np.unique(charge)]

def cuts(rho, n, ising):
    # Transpose the k right spins. Reflection supplies the cut at n-k.
    i = np.arange(2**n)
    count = np.bitwise_count(i).astype(int)
    result = []
    for k in range(1, n//2+1):
        b = 2**k
        # After transposition, Heisenberg conserves the difference in down spins.
        charge = count % 2 if ising else count[i//b] - count[i%b]
        norm = 0.
        for g in sectors(charge):
            # A global spin flip pairs the opposite magnetization differences.
            if not ising and 2*charge[g[0]] > n-2*k:
                continue
            copies = 1 if ising or 2*charge[g[0]] == n-2*k else 2
            row = g[:,None]//b*b + g[None,:]%b
            norm += copies * abs(np.linalg.eigvalsh(rho[row, row.T])).sum()
        result.append(float(np.log(norm)))
    return result + result[:(n-1)//2][::-1]

data = {}
for name, order in [("Heisenberg",12), ("Ising",10)]:
    ising = name == "Ising"
    step = 6 if ising else 3
    grid = [step*j/10 for j in range(2 if ising else 3,34)]
    fixed = [2,3,4,5,6,8,10,15,20,30,40,60] if ising else [3,4,5,6,8,10,12,14,20]
    betas = sorted(set(grid + fixed))
    cell = glc.unit_cell([1])
    s = cell.add_site([0])
    m = glc.model(cell, spin=.5, field=[0,0,int(ising)])
    m.add_exchange(s, s, [1], [[-2,0,0],[0,0,0],[0,0,0]] if ising else 1)
    r = glc.nlce(m, order=order, betas=betas, expansion=glc.sites(),
                 solver="ed", arithmetic="double").run(threads=1)
    # In one dimension the nth NLCE sum for log Z is log Z_n - log Z_(n-1).
    logZ = np.cumsum(r.log_partition().values, axis=0)
    energy = np.cumsum(r.energy.values, axis=0)
    field = -Z if ising else 0*Z
    bond = -2*np.kron(X,X) if ising else np.kron(Z,Z) + (np.kron(P,P.T)+np.kron(P.T,P))/2
    H = field
    intervals = []
    for n in range(2, order+1):
        H = np.kron(H, np.eye(2)) + np.kron(np.eye(2**(n-2)), bond + np.kron(np.eye(2),field))
        down = np.bitwise_count(np.arange(2**n))
        blocks = [(g,*np.linalg.eigh(H[np.ix_(g,g)])) for g in sectors(down%2 if ising else down)]
        readings = []
        for beta,z,E in zip(betas, logZ[n-1], energy[n-1]):
            rho = np.zeros_like(H)
            mean = 0.
            for g,e,U in blocks:
                p = np.exp(-beta*e-z)
                rho[np.ix_(g,g)] = (U*p) @ U.T
                mean += e @ p
            assert abs(rho.trace()-1) < 1e-9 and abs(mean-E) < 1e-8
            readings.append(dict(logZ=z, energy=E, trace=rho.trace(), mean=mean, cuts=cuts(rho,n,ising)))
        intervals.append(readings)
    data[name] = dict(betas=betas, intervals=intervals)



ground = []
for j in range(10,251,3):
    J = j/100
    m = glc.model(glc.unit_cell([1,0],[0,1]))
    # With D = 1/2 - Sz the pair -J D_i D_j and onsite -2 J Sz leave
    # a field J/2 along z for each missing neighbour on an open cluster.
    s = m.add_local([[-J,-.5],[-.5,J]], {"D":[[0,0],[0,1]]}, position=[0,0], physical_spins=1)
    for step in ([1,0],[0,1]):
        m.add_product(s, "D", s, "D", step, -J)
    calc = glc.nlce(m, order=8, expansion=glc.sites(), symmetry=True,
                    solver="ed", ground_state=True, arithmetic="double")
    result = glc.renyi_entropy(calc, planes=[([1,0],.5)], indices=[.5], threads=3)
    ground.append([J, result.orders, result.entropy(.5).values])

with open("result.json", "w") as f:
    json.dump(dict(chains=data, ground=ground), f, allow_nan=False)
