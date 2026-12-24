"""XXZ chain in a field. Divide log Z by −β for free energy through β⁶."""
import glc
import json

# Work in quarter units so all exact couplings are integers.
data = {}
for delta in (0,1,2,4,-2):
    for h in (0,1,2,4):
        m = glc.model(field=[0,0,2*h])
        spin = m.add_spin(.5)
        m.add_exchange(spin,spin,[1],[[-4,0,0],[0,-4,0],[0,0,-delta]])
        c = glc.high_temperature(m,order=7,arithmetic="rational")
        r = c.run(threads=1)
        data[f"{delta},{h}"] = r.log_partition().coefficients_text

# Fig. 3 also gives a [5/5] susceptibility. Use antiferromagnetic exchange in tenths.
for delta in (1,2,3,10):
    for J in (-1,):
        m = glc.model()
        s = m.add_spin(.5)
        m.add_exchange(s,s,[1],[[-10*J,0,0],[0,-10*J,0],[0,0,-delta*J]])
        c = glc.high_temperature(m,order=11,arithmetic="rational")
        c.add_observable("z",glc.spin("z"))
        r = c.run(threads=1)
        data[f"chi_{delta}_{J}"] = r.susceptibility("z").coefficients_text

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
