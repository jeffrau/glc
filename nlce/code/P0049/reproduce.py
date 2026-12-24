import glc, json

with open("parameters.json") as f:
    settings = json.load(f)
data = {}
for key, (h, longitudinal, rotate, quantity, order, solver) in settings.items():
    # A rotation exchanges the Ising and transverse axes for small gaps.
    field = [-2*longitudinal, 0, 2*h] if rotate else [-2*h, 0, -2*longitudinal]
    z = [2,0,0] if rotate else [0,0,2]
    m = glc.model(glc.unit_cell([1,0], [0,1]), field=field)
    a = m.add_spin(.5, [0,0])
    for delta in ([1,0], [0,1]):
        m.add_exchange(a, a, delta, [[-u*v for u in z] for v in z])
    family = glc.bonds() if key.startswith("B_") else glc.sites()
    calc = glc.nlce(m, order=order, expansion=family, ground_state=True, solver=solver)
    calc.add_expectation("Z", glc.spin(z))
    if quantity == "variance":
        calc.add_covariances(momenta=[[0,0]])
    if quantity == "susceptibility":
        calc.add_susceptibility("Z")
    result = calc.run(threads=1)
    series = result.expectation("Z")
    if quantity == "variance":
        series = result.variance("Z", momentum=[0,0])
    if quantity == "susceptibility":
        series = result.susceptibility("Z")
    data[key] = [term[0] for term in series.increments]
with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
