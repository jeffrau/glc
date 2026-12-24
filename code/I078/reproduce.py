"""End magnetization of the semi-infinite XYZ chain in the Néel branch."""
import glc
import json

data = {}
for length in (12,14):
    for gamma in (0, .25, .5, .75, 1):
        chain = glc.model()
        sites = [chain.add_spin(.5,[j]) for j in range(length)]
        for i,j in zip(sites,sites[1:]):
            # σ = 2S. V = −2(Q + ΓQ′).
            chain.add_exchange(i,j,[0],[[-4*(1+gamma),0,0],[0,-4*(1-gamma),0],[0,0,2]])
        axes = [[0,0,(-1)**(j+1)] for j in range(length)]
        calc = glc.ising(chain,axes=axes,order=4,algorithm="sites")
        calc.add_observable("end", glc.spin("z",weights=[2*length]+[0]*(length-1)))
        data[f"{length}_{gamma}"] = calc.run(threads=1).expectation("end").coefficients
with open("result.json","w") as stream:
    json.dump(data,stream)
