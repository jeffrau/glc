import glc, json, numpy as np
from itertools import combinations

with open("temperatures.json") as f:
    T = np.array(json.load(f)) * 0.08617333262145
rng = np.random.default_rng(450002)
samples = []
for replicate in range(16):
    u = np.array([(rng.permutation(128) + rng.random(128)) / 128 for _ in range(7)])
    chi = np.zeros(len(T))
    for h in .2 * np.tan(np.pi * u.T / 2):
        # After subtraction the two-tetrahedron sum per spin is χ₇ − 3χ₄/2.
        for n, weight in ((4, -1.5), (7, 1)):
            m = glc.model(glc.unit_cell([1]))
            a = [m.add_spin(.5, [i/n], field=[2*h[i],0,0]) for i in range(n)]
            for first in range(1, n, 3):
                for i,j in combinations([0, first, first+1, first+2], 2):
                    m.add_exchange(a[i], a[j], [0], [[0,0,0],[0,0,0],[0,0,.08]])
            calc = glc.nlce(m, order=1, expansion=glc.cells(), temperatures=T.tolist(), arithmetic="double")
            calc.add_expectation("Z", glc.spin([0,0,2], weights=(np.array([1,1,-1,-1,1,-1,-1][:n])/np.sqrt(3)).tolist()))
            calc.add_susceptibility("Z")
            chi += weight * np.array(calc.run(threads=1).susceptibility("Z",per="cell").at_order(1)) / 128
    samples.append(chi.tolist())
with open("result.json", "w") as f:
    json.dump(samples, f)
