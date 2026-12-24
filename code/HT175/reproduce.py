"""Integrable higher-spin chains. The field couples to 2 Sᶻ in Tsuboi's convention."""
from itertools import product
from math import sqrt
import json
import glc

data = {}
# Increasing powers of S·S in Eq. (2.2). The constant drops out of C and χ.
# Keep the dense thermal response small as the local dimension grows from 3 to 5.
for spin,order,poly in [(1,8,[1/2,-1/2]), (1.5,7,[-27/216,8/216,16/216]),
                         (2,6,[234/432,43/432,-10/432,-3/432])]:
    d = range(int(2*spin)+1)
    z = [[(spin-i)*(i==j) for j in d] for i in d]
    up = [[sqrt(j*(2*spin+1-j)/2)*(i+1==j) for j in d] for i in d]
    # S·S = Z Z + U D + D U, with U = S⁺/√2.
    op = {"Z":z, "U":up, "D":list(zip(*up))}
    model = glc.model()
    terms = []
    for k,c in enumerate(poly,1):
        for word in map("".join, product("ZUD",repeat=k)):
            if k>1:
                a,b = op[word[:-1]],op[word[-1]]
                op[word] = [[sum(a[i][n]*b[n][j] for n in d) for j in d] for i in d]
            terms.append((word,word.translate(str.maketrans("UD","DU")),c))
    site = model.add_local([[0 for j in d] for i in d], op)
    for a,b,c in terms:
        model.add_product(site,a,site,b,[1],c)
    calc = glc.high_temperature(model, order=order, limits={"max_local_workspace_bytes":10*1024**3})
    calc.add_observable("M", glc.operator(site,"Z",2))
    r = calc.run(threads=1)
    data[spin] = [r.log_partition(per="cell").coefficients, r.susceptibility("M",per="cell").coefficients]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
