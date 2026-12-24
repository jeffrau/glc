import glc, json

# On each open chain the Jordan-Wigner map sends the hopping to
# -2 (Sx Sx + Sy Sy), with no boundary twist or parity projection.
cell = glc.unit_cell([1])
a = cell.add_site([0])
model = glc.model(cell,spin=.5)
model.add_exchange(a,a,[1], [[-2,0,0],[0,-2,0],[0,0,0]])
calc = glc.nlce(model,order=15,temperatures=[0.2,1.0],arithmetic="double")
calc.run(threads=1).save("result.json")
