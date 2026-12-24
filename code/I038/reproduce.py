"""Diamond antiferromagnet in units J=1."""
import glc
import json

cell = glc.unit_cell([0,.5,.5],[.5,0,.5],[.5,.5,0])
cell.add_site([0,0,0])
cell.add_site([.25,.25,.25])
out = {}
for key,s,n in [("half",.5,16), ("one",1,12), ("three",1.5,8)]:
    model = glc.model(cell,spin=s)
    model.add_exchange(glc.neighbours(cell),1)
    if s==.5:
        ordered = glc.ising(model,axes=[[0,0,1],[0,0,-1]],order=12,algorithm="sites",
                            symmetry=True,arithmetic="rational",limits=dict(max_clusters=250000))
        ordered.add_observable("ms",glc.spin("z",weights=[1,-1]))
        out["ground"] = ordered.run(threads=4).to_dict()["series"]
    route = dict(algorithm="abstract_graphs",arithmetic="rational") if s<=1 else dict(symmetry=True,arithmetic="quad")
    calc = glc.high_temperature(model,order=n,limits=dict(max_clusters=12000000),**route)
    for field,sign in [("u",1),("s",-1)]:
        calc.add_expectation(field,glc.spin("z",weights=[1,sign]))
        calc.add_susceptibility(field)
    result = calc.run(threads=4)
    out[key] = (result.to_dict() if s<=1 else result.to_decimal_dict())["series"]
json.dump(out,open("result.json","w"),default=str)
