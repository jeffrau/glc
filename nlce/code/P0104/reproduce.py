import json, glc, numpy as np

rng = np.random.default_rng(4919)
data = {}
for n in [4,6,8]:
    for family in ["TF","MF"]:
        k = (2 if family=="TF" else 3)*n-1
        for domain, bound in [("regional",2/np.sqrt(k)),("broad",1)]:
            errors = []
            for h in rng.uniform(-bound,bound,(128,k)):
                m = glc.model()
                sites = [m.add_spin(.5) for _ in range(n)]
                probes = {}
                for j,a in enumerate(sites):
                    z = h[2*n-1+j] if family=="MF" else 0
                    m.set_field(a, [-2*h[n-1+j],0,-2*z])
                    for axis in ("xz" if family=="MF" else "x"):
                        probes[axis+str(j)] = glc.spin(axis,weights=[2*int(j==b) for b in range(n)])
                for j in range(n-1):
                    zz = np.diag([0.,0.,4.])
                    link = m.add_exchange(sites[j],sites[j+1],[0],(zz*h[j]).tolist())
                    probes["zz"+str(j)] = glc.bond_operator([link.bond],zz.tolist())
                calc = glc.nlce(m, order=n, expansion=glc.sites(), betas=[2])
                calc.add_expectation(probes)
                r = calc.run(threads=1)
                vec = [r.expectation(q,per="cell") for q in probes]
                errors.append(np.mean([(v.at_order(3)[0]-v.at_order(n)[0])**2 for v in vec]))
            data[family+str(n)+"_"+domain] = errors

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
