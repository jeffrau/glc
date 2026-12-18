#!/usr/bin/env python3
"""Compare full and compact site-cluster operators for all coefficient outputs.

Uses the executable twice per case with compact_states false/true. It checks
energy, static observables, every complex hopping coefficient, and evaluated
bands. The cases exercise spin-half, mixed/higher spins, odd/even orders,
diagonal onsite/bond probes, frozen boundaries and offdiagonal fallback.
This script changes no implementation files.
"""
import argparse,copy,hashlib,json,math,subprocess,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def base(spins=(1,1),order=5,excitations=True):
    J0=[[.4,.11,0],[-.07,.18,0],[0,0,-.9]]
    J1=[[.3,-.06,0],[.08,.23,0],[0,0,-.7]]
    return {"model":{"name":"Oriented anisotropic chain compact-state audit","dimension":1,"field":[0,0,2.2],
        "sites":[{"twice_spin":spins[0],"position":[0,0,0]},{"twice_spin":spins[1],"position":[.5,0,0]}],
        "bonds":[{"a":0,"b":1,"delta":[0,0,0],"J":J0},{"a":1,"b":0,"delta":[1,0,0],"J":J1}]},
        "expansion":{"kind":"ising","algorithm":"sites","reference_axes":[[0,0,1],[0,0,1]],"order":order,"excitations":excitations,"evaluate_at":.23,"momenta":[[0,0,0],[.17,0,0],[.5,0,0]]},
        "limits":{"max_states":8192,"max_clusters":200000,"threads":1,"site_graphs":True,"site_orbits":False},
        "symmetry":{"enabled":False}}

def diagonal_onsite(spins,identity=False):
    matrices=[]
    for s in spins:
        d=s+1;S=s/2
        q=[.7 if identity else .7+.3*(S-i)+.2*(S-i)**2 for i in range(d)]
        matrices.append([[q[i] if i==j else 0 for j in range(d)] for i in range(d)])
    return {"kind":"onsite","name":"identity" if identity else "diagonal_polynomial_with_offset","matrices":matrices}

def cases():
    configurations=[
      ("half_energy_hopping_5",(1,1),5,True,"none"),
      ("half_moment_static_7",(1,1),7,False,"spin"),
      ("half_moment_hopping_7",(1,1),7,True,"spin"),
      ("half_bond_static_7",(1,1),7,False,"bond"),
      ("half_bond_hopping_5",(1,1),5,True,"bond"),
      ("half_diagonal_offset_static_5",(1,1),5,False,"onsite"),
      ("half_identity_static_3",(1,1),3,False,"identity"),
      ("mixed_moment_hopping_5",(1,2),5,True,"spin"),
      ("mixed_bond_hopping_5",(1,2),5,True,"bond"),
      ("mixed_bond_static_7",(1,2),7,False,"bond"),
      ("higher_diagonal_quadrupole_static_4",(2,3),4,False,"onsite"),
      ("higher_bond_hopping_3",(2,3),3,True,"bond"),
      ("first_order_bond_static",(1,1),1,False,"bond")]
    for name,ss,N,ex,probe in configurations:
        c=base(ss,N,ex)
        if probe=="spin":c["observable"]={"kind":"spin","direction":[0,0,1],"weights":[1,.8]}
        elif probe=="bond":c["observable"]={"kind":"bond","bond_indices":[0,1],"tensor":[[0,0,0],[0,0,0],[0,0,.7]]}
        elif probe in ["onsite","identity"]:c["observable"]=diagonal_onsite(ss,probe=="identity")
        yield name,c,True
    c=base((1,2),5,False)
    c["model"]["bonds"].append({"a":0,"b":0,"delta":[1,0,0],"J":[[.12,.03,0],[-.02,.09,0],[0,0,.15]]})
    c["observable"]={"kind":"bond","bond_indices":[0,1,2],"tensor":[[0,0,0],[0,0,0],[0,0,.7]]}
    yield "mixed_triangle_bond_static_5",c,True
    c=copy.deepcopy(c);c["expansion"].update(order=3,excitations=True)
    yield "mixed_triangle_bond_hopping_3",c,True
    c=base((2,2),3,False)
    c["observable"]={"kind":"onsite","name":"offdiagonal_quadrupole","matrices":[[[0,0,1],[0,0,0],[1,0,0]],[[0,0,0],[0,0,0],[0,0,0]]]}
    yield "offdiagonal_onsite_quadrupole_fallback",c,False
    c=base((2,2),3,True)
    c["observable"]={"kind":"bond","bond_indices":[0],"tensor":[[1,0,0],[0,0,0],[0,0,0]]}
    yield "offdiagonal_bond_fallback",c,False
    c=base((1,1),5,False)
    R=[[0,0,1],[0,1,0],[-1,0,0]]
    for b in c["model"]["bonds"]:
        J=b["J"];b["J"]=[[sum(R[i][a]*J[a][d]*R[j][d] for a in range(3) for d in range(3)) for j in range(3)] for i in range(3)]
    c["model"]["field"]=[2.2,0,0];c["expansion"]["reference_axes"]=[[1,0,0],[1,0,0]]
    c["observable"]={"kind":"spin","direction":[1,0,0]}
    yield "rotated_product_basis_diagonal_probe",c,True
    c=base((1,1),3,True);c["limits"]["parity_bloch"]=False
    c["observable"]={"kind":"bond","bond_indices":[0,1],"tensor":[[0,0,0],[0,0,0],[0,0,1]]}
    yield "unitary_hopping_backend_diagonal_bond",c,True

def rejection_cases():
    c=base((2,2),2,False)
    c["model"]["name"]="Hidden degenerate vacuum dimer"
    c["model"]["field"]=[0,0,0]
    c["model"]["bonds"]=[{"a":0,"b":1,"delta":[0,0,0],"J":[[.4,0,0],[0,-.4,0],[0,0,-1]]}]
    yield "hidden_vacuum_degeneracy_reject",c,["degenerate","unstable"]
    c=base((3,2),2,True)
    c["model"]["name"]="Hidden one-particle resonance dimer"
    c["model"]["field"]=[0,0,0]
    for atom,levels in zip(c["model"]["sites"],[[0,3,1,.4],[0,1.4,2.6]]):
        atom["onsite"]=[[v if i==j else 0 for j in range(len(levels))] for i,v in enumerate(levels)]
    c["model"]["bonds"]=[{"a":0,"b":1,"delta":[0,0,0],"J":[[.2,0,0],[0,-.2,0],[0,0,0]]}]
    yield "hidden_oneparticle_resonance_reject",c,["resonan"]

def compare(name,plain,compact):
    checks=0;worst=0.
    def check(a,b,label):
        nonlocal checks,worst
        error=abs(a-b);checks+=1;worst=max(worst,error)
        if not math.isfinite(error) or error>2e-10*(1+abs(a)):
            raise AssertionError((name,label,a,b,error))
    assert plain["computed_order"]==compact["computed_order"]
    assert plain["series"].keys()==compact["series"].keys()
    for key,value in plain["series"].items():
        right=compact["series"][key]
        assert value["known_order"]==right["known_order"]
        assert len(value["coefficients"])==len(right["coefficients"])
        for n,(a,b) in enumerate(zip(value["coefficients"],right["coefficients"])):check(a,b,(key,n))
    maps=[{(h["a"],h["b"],tuple(h["delta"])):h["coefficients"] for h in x.get("hopping",[])} for x in [plain,compact]]
    zeros=[[0.,0.]]*(plain["computed_order"]+1)
    for key in maps[0].keys()|maps[1].keys():
        left=maps[0].get(key,zeros);right=maps[1].get(key,zeros);assert len(left)==len(right)
        for n,(a,b) in enumerate(zip(left,right)):
            for component,(x,y) in enumerate(zip(a,b)):check(x,y,("hopping",key,n,component))
    assert len(plain.get("bands",[]))==len(compact.get("bands",[]))
    for i,(a,b) in enumerate(zip(plain.get("bands",[]),compact.get("bands",[]))):
        assert len(a["energies"])==len(b["energies"])
        for j,(x,y) in enumerate(zip(a["energies"],b["energies"])):check(x,y,("band",i,j))
    if name.startswith("mixed_triangle_"):
        assert abs(plain["series"]["energy_per_site"]["coefficients"][3])>1e-9
    if name=="half_identity_static_3":
        q=compact["series"]["observable_per_site"]["coefficients"]
        check(q[0],.7,"identity reference")
        for n,v in enumerate(q[1:],1):check(v,0.,("identity correction",n))
    return checks,worst

def run(binary,selected=None):
    records=[]
    with tempfile.TemporaryDirectory(prefix="glc-site-compact-") as tmp:
        for name,cfg,eligible in cases():
            if selected and name not in selected:continue
            data=[];times=[]
            for enabled in [False,True]:
                c=copy.deepcopy(cfg);c["limits"]["compact_states"]=enabled
                path=Path(tmp)/"input.json";path.write_text(json.dumps(c))
                start=time.monotonic();p=subprocess.run([str(binary),"run",str(path)],text=True,capture_output=True)
                if p.returncode:raise RuntimeError(f"{name}, compact={enabled}: {p.stderr}")
                data.append(json.loads(p.stdout));times.append(time.monotonic()-start)
            full,small=data;checks,worst=compare(name,full,small)
            screening=small["reference_screening"]
            assert sum(screening.values())==small["kernel_batching"]["evaluated_kernels"]
            if not eligible:assert screening["certified_clusters"]==0
            fd=full["largest_cluster_states"];rd=small["largest_cluster_states"]
            assert rd<=fd,(name,fd,rd)
            if not eligible:assert rd==fd,(name,"offdiagonal probe must retain full assembly",fd,rd)
            if name=="offdiagonal_onsite_quadrupole_fallback":
                assert abs(full["series"]["observable_per_site"]["coefficients"][2])>1e-7
            record={"name":name,"input":cfg,"diagonal_probe_eligible":eligible,"order":full["computed_order"],"excitations":cfg["expansion"]["excitations"],"coefficient_checks":checks,"maximum_error":worst,"full_largest_cluster_states":fd,"compact_largest_cluster_states":rd,"full_seconds":times[0],"compact_seconds":times[1],"reference_series":full["series"],"reference_hopping":full.get("hopping",[]),"passed":True}
            records.append(record)
            print(json.dumps({k:record[k] for k in ["name","order","coefficient_checks","maximum_error","full_largest_cluster_states","compact_largest_cluster_states"]}),flush=True)
    with tempfile.TemporaryDirectory(prefix="glc-site-compact-reject-") as tmp:
        for name,cfg,tokens in rejection_cases():
            if selected and name not in selected:continue
            outcomes=[]
            for enabled in [False,True]:
                c=copy.deepcopy(cfg);c["limits"]["compact_states"]=enabled
                path=Path(tmp)/"input.json";path.write_text(json.dumps(c))
                p=subprocess.run([str(binary),"run",str(path)],capture_output=True,text=True)
                good=p.returncode!=0 and any(t in p.stderr.lower() for t in tokens)
                assert good,(name,enabled,"expected reference rejection",p.returncode,p.stderr)
                outcomes.append({"compact_states":enabled,"exit_code":p.returncode,"stderr":p.stderr.strip()})
            # Even when the offending state lies beyond the return radius,
            # strict mode must stop before falling back to the full diagonal.
            c["limits"]["require_site_certificate"]=True
            path.write_text(json.dumps(c))
            p=subprocess.run([str(binary),"run",str(path)],capture_output=True,text=True)
            assert p.returncode!=0 and "site reference certificate failed" in p.stderr,(name,p.stderr)
            outcomes.append({"require_site_certificate":True,"exit_code":p.returncode,"stderr":p.stderr.strip()})
            records.append({"name":name,"input":cfg,"expected_reference_rejection":True,"outcomes":outcomes,"coefficient_checks":0,"maximum_error":0.,"passed":True})
            print(json.dumps({"name":name,"both_modes_rejected":True}),flush=True)
    assert records
    return {"schema_version":1,"status":"passed","method":"Same finite-site-cluster calculation with independent full Kronecker assembly (compact_states=false) versus matrix-free graph-radius assembly (true), comparing every reported energy/observable/hopping coefficient and evaluated bands.","binary":str(binary),"binary_sha256":hashlib.sha256(binary.read_bytes()).hexdigest(),"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"coefficient_tolerance":"2e-10*(1+abs(full coefficient))","records":records,"total_coefficient_checks":sum(r["coefficient_checks"] for r in records),"maximum_error":max(r["maximum_error"] for r in records)}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--binary",type=Path,default=ROOT/"build/glc");p.add_argument("--report",type=Path);p.add_argument("--only",action="append",help="Run only the named case; repeat to select several.")
    a=p.parse_args();r=run(a.binary.resolve(),set(a.only) if a.only else None)
    if a.report:
        with a.report.open("x") as f:json.dump(r,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps({"status":r["status"],"cases":len(r["records"]),"coefficient_checks":r["total_coefficient_checks"],"maximum_error":r["maximum_error"]}),flush=True)
if __name__=="__main__":main()
