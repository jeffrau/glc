import glc, json

def solve(x,order):
    chain = glc.model(field=[0, 0, 2])
    a = chain.add_spin(.5)
    chain.add_exchange(a, a, [1], [[-4*x,0,0], [0,0,0], [0,0,0]])
    def run(solver):
        c = glc.nlce(chain, expansion=glc.rectangles(), order=order,
                     ground_state=True, solver=solver)
        return c.run(threads=1)
    try:
        r = run("auto")
    except RuntimeError as err:
        if "converge" not in str(err):
            raise
        r = run("ed")
    return [r.energy.at_order(n)[0] for n in range(1, r.order+1)]

with open("couplings.json") as f:
    grid = json.load(f)
data = {str(x):solve(x,12) for x in grid}
data["critical"] = solve(1,18)
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
