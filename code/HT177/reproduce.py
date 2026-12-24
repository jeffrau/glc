"""SU(4) ladder, Eq. (1). Energies are in units of the rung exchange."""
from itertools import product
import json
import numpy as np
import glc

d = range(4)
op = {f"{a}{b}": [[int(i == a and j == b) for j in d] for i in d] for a, b in product(d, repeat=2)}
op["I"] = np.eye(4).tolist()

temperatures = [.5, 1, 2]
data = []
for h in [0, .75]:
    # The transfer matrix in Eq. (5) uses a singlet energy of −1 and a triplet centre of zero.
    rung = [[-h, 0, 0, 0], [0, -.5, .5, 0], [0, .5, -.5, 0], [0, 0, 0, h]]
    for count, radius in [(16, .12), (20, .16), (24, .20), (0, 0)]:
        exchanges = radius * np.polynomial.chebyshev.chebpts1(count) if count else [-.083, .037]
        for j in exchanges:
            m = glc.model()
            r = m.add_local(rung, op)
            # Exchange both spins together. The leg interaction in this energy convention is j(P − I).
            for a, b in product(d, repeat=2):
                m.add_product(r, f"{a}{b}", r, f"{b}{a}", [1], float(j))
            m.add_product(r, "I", r, "I", [1], -float(j))
            # Two insertions can connect at most three neighbouring rungs.
            calc = glc.nlce(m, expansion=glc.cells(), order=3, temperatures=temperatures)
            data.append([h, count, radius, float(j), calc.run().log_partition(per="cell").values])

free_temperatures = temperatures
# Fig. 3. Order five in the leg exchange requires six adjacent rungs.
# In the triplet/singlet basis the last state is the nonmagnetic singlet.
T = [3.295260261, 5.299334638, 7.303409014, 9.293927142, 11.297996709, 13.302071086, 15.292584404, 17.296658781, 19.300733158, 21.304802726, 23.295325662, 25.29939523, 27.303469606, 29.293987734, 31.29806211, 33.301819101, 35.292649805, 37.296406796, 39.300481172, 41.291321495, 43.295068867, 45.299143244, 47.303217621, 49.293730939, 51.297805316, 53.301879693, 55.292402629, 57.296467388, 59.300541764, 61.291055083, 63.295129459, 65.299203836, 67.289726772, 69.293801149, 71.297865908, 73.301940285, 75.292453603, 77.29652798, 79.300602356, 81.291125292, 83.295190051, 85.298947042, 87.289777746, 89.293544354, 91.297609113, 93.288132049, 95.292196808, 97.296280803, 99.300345562, 99.892204012]
temperatures = [x/13.5 for x in T]
op["Z"] = np.diag([1.,0.,-1.,0.]).tolist()
rung = np.diag([0.,0.,0.,-1.]).tolist()
curves = []
for count, width in [(14,.08),(18,.115)]:
    for j in width*np.polynomial.chebyshev.chebpts1(count):
        m = glc.model()
        r = m.add_local(rung,op)
        for a,b in product(d,repeat=2):
            m.add_product(r,f"{a}{b}",r,f"{b}{a}",[1], j)
        m.add_product(r,"I",r,"I",[1],-j)
        calc = glc.nlce(m, expansion=glc.cells(), order=6, temperatures=temperatures)
        calc.add_observable("Z", glc.operator(r,"Z"))
        out = calc.run(threads=2)
        chi = out.susceptibility("Z",per="cell").values
        curves.append([count,width,float(j),chi[-1]])
with open("result.json","w") as f:
    json.dump([free_temperatures, data, T, curves], f, allow_nan=False)
