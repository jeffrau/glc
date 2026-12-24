"""Domb and Sykes, Appendix I. One exchange per FCC edge."""
import glc
import json

cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
cell.add_site([0,0,0])
data = {}
for spin in (.5,1):
    model = glc.model(cell,spin=spin)
    model.add_exchange(glc.neighbours(cell), [[0,0,0],[0,0,0],[0,0,-1]])
    calc = glc.high_temperature(model, order=8, algorithm="abstract_graphs")
    data[f"ising,{spin}"] = calc.run(threads=2).to_dict()

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
