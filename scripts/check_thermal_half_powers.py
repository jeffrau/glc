#!/usr/bin/env python3
"""Compare complete-engine thermal half powers with the original recurrence.

All-analytic-disabled modes isolate the new trace implementation. Additional
modes check composition with path/cycle shortcuts. Disconnected periodic cells
also have an independent dense polynomial-matrix reference. Reports are created
exclusively and never overwrite previous evidence. Requires NumPy.
"""
import argparse, copy, hashlib, json, math, subprocess, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
TOL=1e-12
DENSE_TOL=2e-12

def digest(b):return hashlib.sha256(b).hexdigest()
def spin(s2):
    d=s2+1;s=np.longdouble(s2)/2
    plus=np.zeros((d,d),dtype=np.clongdouble)
    for k in range(1,d):
        m=s-k;plus[k-1,k]=np.sqrt(s*(s+1)-m*(m+1))
    return [(plus+plus.conj().T)/2,(plus-plus.conj().T)/(2j),
            np.diag(np.array([s-k for k in range(d)],dtype=np.clongdouble))]
def encode(a):
    return [[[float(v.real),float(v.imag)] if v.imag else float(v.real) for v in row] for row in a]
def decode(a):
    return np.array([[complex(*v) if isinstance(v,list) else v for v in row] for row in a],dtype=np.clongdouble)
def onsite(s2,probe=False,identity=False):
    x,y,z=spin(s2);eye=np.eye(s2+1,dtype=np.clongdouble)
    if identity:return encode(np.longdouble(".37")*eye)
    if probe:return encode(.11*eye+.25*x-.37*y+.18*z+.09*(x@z+z@x))
    return encode(.07*z@z+.03*(x@y+y@x)+.02*x)

def base(order,spins=(1,2),chain=False,probe="onsite"):
    J=[[.7,.12,-.08],[-.10,.6,.14],[.09,-.06,.8]]
    sites=[{"twice_spin":s,"position":[a/2,0,0],
            "onsite":onsite(s),"g":[[1,.07,0],[-.03,.9,.05],[.02,0,1.1]]}
           for a,s in enumerate(spins)]
    bonds=[{"a":0,"b":1,"delta":[0,0,0],"J":J}]
    if chain:bonds.append({"a":1,"b":0,"delta":[1,0,0],"J":[[.5,-.04,.09],[.08,.73,-.12],[-.02,.06,.61]]})
    c={"model":{"name":"Half-power complete-engine controlled chain" if chain else "Repeated independent mixed-spin dimer",
                "dimension":1,"sites":sites,"bonds":bonds,"field":[.17,-.23,.31],"mu_b":1.2},
       "expansion":{"kind":"high_temperature","order":order},
       "limits":{"max_states":2048,"max_clusters":200000,"kernel_cache_bytes":67108864,
                 "threads":1,"thermal_graphs":True,"thermal_real_arithmetic":True},
       "symmetry":{"enabled":False}}
    if probe in ["onsite","identity"]:
        c["observable"]={"kind":"onsite","matrices":[onsite(s,probe=True,identity=probe=="identity") for s in spins]}
    elif probe=="bond":
        c["observable"]={"kind":"bond","bond_indices":list(range(len(bonds))),
            "tensor":[[.2,-.17,.08],[.11,.31,-.06],[-.12,.04,.27]]}
    elif probe=="moment":
        c["observable"]={"kind":"moment","direction":[.2,.5,-.1],"weights":[1,-.7]}
    elif probe!="none":raise ValueError(probe)
    return c

def cases():
    for n in [3,4,7,8]:
        for probe in ["onsite","bond","none","identity"]:
            yield "mixed_dimer_%s_%d"%(probe,n),base(n,probe=probe),True
    for n in [3,4]:
        yield "complex_chain_onsite_%d"%n,base(n,(1,1),True,"onsite"),False
        yield "mixed_chain_bond_%d"%n,base(n,(1,2),True,"bond"),False
    for n in [7,8]:
        c=json.loads((ROOT/"examples/native/heisenberg_chain.json").read_text())
        c["expansion"]["order"]=n;c["limits"]={"max_states":2048,"max_clusters":200000,"threads":1,"kernel_cache_bytes":67108864}
        c["symmetry"]={"enabled":False}
        yield "real_heisenberg_scalar_sectors_%d"%n,copy.deepcopy(c),False
        c["limits"]["thermal_real_arithmetic"]=False
        yield "complex_arithmetic_heisenberg_%d"%n,copy.deepcopy(c),False
        c["limits"]["thermal_real_arithmetic"]=True
        c["model"]["bonds"][0]["J"]=[[.4,.05,-.03],[-.08,.6,.04],[.02,-.06,.8]]
        c["observable"]={"kind":"spin","direction":[.2,.5,-.1]}
        yield "anisotropic_chain_linear_probe_%d"%n,c,False
    yield "higher_mixed_dimer_onsite_7",base(7,(2,3),False,"onsite"),True
    yield "higher_mixed_dimer_bond_8",base(8,(2,3),False,"bond"),True
    yield "mixed_dimer_local_g_moment_4",base(4,probe="moment"),True

MODES=[
    ("full_generic",False,False,False,False),
    ("half_generic",True,False,False,False),
    ("full_scalar",False,True,False,False),
    ("half_scalar",True,True,False,False),
    ("half_analytic_without_next_path",True,True,True,False),
    ("half_all_analytic",True,True,True,True)]

def poly_product(p,q):
    out=[np.zeros_like(p[0]) for _ in range(len(p)+len(q)-1)]
    for i,x in enumerate(p):
        for j,y in enumerate(q):out[i+j]+=x@y
    return out
def poly_power(h,a,n):
    out=[np.eye(len(h),dtype=np.clongdouble)];p=[h,a]
    while n:
        if n&1:out=poly_product(out,p)
        n//=2
        if n:p=poly_product(p,p)
    return out
def embed(local,which,dims):
    out=np.ones((1,1),dtype=np.clongdouble)
    for i,d in enumerate(dims):out=np.kron(out,local if i==which else np.eye(d,dtype=np.clongdouble))
    return out
def independent_cell_matrices(cfg):
    m=cfg["model"];atoms=m["sites"];dims=[x["twice_spin"]+1 for x in atoms]
    ops=[[embed(x,a,dims) for x in spin(s["twice_spin"])] for a,s in enumerate(atoms)]
    d=math.prod(dims);h=np.zeros((d,d),dtype=np.clongdouble);q=np.zeros_like(h)
    field=np.array(m.get("field",[0,0,0]),dtype=np.longdouble)
    for a,atom in enumerate(atoms):
        h+=embed(decode(atom.get("onsite",np.zeros((dims[a],dims[a])).tolist())),a,dims)
        effective=np.longdouble(m.get("mu_b",1))*np.array(atom.get("g",np.eye(3).tolist()),dtype=np.longdouble).T@field
        for k in range(3):h-=effective[k]*ops[a][k]
    for b in m["bonds"]:
        if any(b["delta"]):raise ValueError("Direct finite-cell reference requires disconnected translation cells")
        for i in range(3):
            for j in range(3):h+=b["J"][i][j]*(ops[b["a"]][i]@ops[b["b"]][j])
    probe=cfg.get("observable")
    if probe:
        kind=probe["kind"]
        if kind=="onsite":
            for a,mat in enumerate(probe["matrices"]):q+=embed(decode(mat),a,dims)
        elif kind=="bond":
            for bidx in probe["bond_indices"]:
                b=m["bonds"][bidx]
                for i in range(3):
                    for j in range(3):q+=probe["tensor"][i][j]*(ops[b["a"]][i]@ops[b["b"]][j])
        elif kind in ["spin","moment"]:
            for a,atom in enumerate(atoms):
                direction=np.array(probe["direction"],dtype=np.longdouble)
                if kind=="moment":direction=np.longdouble(m.get("mu_b",1))*np.array(atom.get("g",np.eye(3).tolist()),dtype=np.longdouble).T@direction
                direction*=probe.get("weights",[1]*len(atoms))[a]
                for k in range(3):q+=direction[k]*ops[a][k]
        else:raise ValueError(kind)
    return h,q
def divide(a,b):
    out=np.zeros_like(a)
    for n in range(len(a)):out[n]=(a[n]-sum(b[k]*out[n-k] for k in range(1,n+1)))/b[0]
    return out
def convolution(a,b):
    out=np.zeros_like(a)
    for n in range(len(a)):out[n]=sum(a[k]*b[n-k] for k in range(n+1))
    return out
def independent_cell_series(cfg):
    h,q=independent_cell_matrices(cfg);n=cfg["expansion"]["order"];d=len(h)
    z=np.zeros((3,n+1),dtype=np.clongdouble)
    for k in range(n+1):
        p=poly_power(h,-q,k)
        for j in range(min(3,k+1)):z[j,k]=np.trace(p[j])*np.longdouble((-1)**k)/np.longdouble(math.factorial(k)*d)
    l0=np.zeros(n+1,dtype=np.clongdouble)
    for k in range(1,n+1):l0[k]=z[0,k]-sum(j*l0[j]*z[0,k-j] for j in range(1,k))/k
    l0[0]=np.log(np.longdouble(d))
    l1=divide(z[1],z[0]);l2=divide(z[2],z[0])-convolution(l1,l1)/2
    result={"log_partition":l0,"energy":np.array([-(k+1)*l0[k+1] for k in range(n)]),
            "heat_capacity_over_kB":np.array([k*(k-1)*l0[k] for k in range(n+1)]),
            "entropy_over_kB":np.array([(1-k)*l0[k] for k in range(n+1)])}
    if "observable" in cfg:result.update(observable=l1[1:],susceptibility=2*l2[1:])
    expanded={}
    for key,values in result.items():
        for suffix,scale in [("_per_cell",1),("_per_site",1/len(cfg["model"]["sites"]))]:
            expanded[key+suffix]=[float(x.real*scale) for x in values]
    diagnostics={"hilbert_dimension":d,"H_maximum_imaginary_entry":float(np.max(abs(h.imag))),
        "Q_maximum_imaginary_entry":float(np.max(abs(q.imag))),
        "commutator_maximum_entry":float(np.max(abs(h@q-q@h))),
        "H_hermiticity_residual":float(np.max(abs(h-h.conj().T))),
        "Q_hermiticity_residual":float(np.max(abs(q-q.conj().T))),
        "source_trace_maximum_imaginary_residual":float(np.max(abs(z.imag))),
        "method":"Independent NumPy Kronecker assembly; all-source-degree polynomial-matrix binary powers of H-sQ; formal scalar log/division. Repeated disconnected cells are exact per-cell thermodynamic references."}
    return expanded,diagnostics

def compare_series(left,right,tolerance,plain_arrays=False):
    count=0;worst=0.;worst_ratio=0.;failures=[]
    if set(left)!=set(right):raise ValueError("Series key mismatch")
    for key,ls in left.items():
        rs=right[key]
        if plain_arrays:rv=rs
        else:
            for meta in ["known_order","variable","normalization"]:
                if ls[meta]!=rs[meta]:raise ValueError("Series metadata mismatch: "+key+" "+meta)
            rv=rs["coefficients"]
        lv=ls["coefficients"]
        if len(lv)!=ls["known_order"]+1 or len(lv)!=len(rv):raise ValueError("Incomplete series: "+key)
        for n,(x,y) in enumerate(zip(lv,rv)):
            err=abs(x-y);allowed=tolerance*(1+abs(y));count+=1
            worst=max(worst,err);worst_ratio=max(worst_ratio,err/allowed)
            if not math.isfinite(err) or err>allowed:failures.append({"series":key,"power":n,"computed":x,"reference":y,"absolute_error":err,"allowed":allowed})
    return {"coefficient_checks":count,"maximum_absolute_error":worst,"maximum_error_over_allowance":worst_ratio,
        "tolerance":tolerance,"failure_count":len(failures),"failures":failures,"passed":not failures}

def run(binary,selected,timeout):
    bhash=digest(binary.read_bytes());records=[]
    with tempfile.TemporaryDirectory(prefix="glc-half-powers-engine-") as tmp:
        for name,cfg,disconnected in cases():
            if selected and name not in selected:continue
            row={"name":name,"input":cfg,"disconnected_cell_exact_reference":disconnected,"runs":[],"comparisons":[]}
            outputs={}
            for label,half,scalar,analytic,next_path in MODES:
                c=copy.deepcopy(cfg)
                c.setdefault("limits",{}).update(thermal_half_powers=half,thermal_scalar_sources=scalar,
                    thermal_path_weights=analytic,thermal_next_path_weights=next_path)
                text=json.dumps(c,sort_keys=True,separators=(",",":"));p=Path(tmp)/"input.json";p.write_text(text)
                start=time.monotonic()
                try:
                    proc=subprocess.run([str(binary),"run",str(p)],capture_output=True,text=True,timeout=timeout)
                    meta={"mode":label,"half_powers":half,"scalar_sources":scalar,"analytic_paths_cycles":analytic,
                        "next_path_weights":next_path,"elapsed_seconds":time.monotonic()-start,"returncode":proc.returncode,
                        "input_sha256":digest(text.encode()),"stdout_sha256":digest(proc.stdout.encode()),"stderr":proc.stderr}
                    if proc.returncode:raise RuntimeError(proc.stderr)
                    data=json.loads(proc.stdout)
                    if data["input"]!=c or data["computed_order"]!=c["expansion"]["order"]:raise ValueError("Embedded input/order mismatch")
                    if data["backend"]!="high_temperature":raise ValueError("Wrong backend")
                    meta.update(software_version=data["software_version"],cluster_count=data["cluster_count"],
                        forbidden_weight_residual=data.get("forbidden_weight_residual"),series=data["series"])
                    outputs[label]=data
                except (subprocess.TimeoutExpired,RuntimeError,ValueError,KeyError) as exc:
                    meta={"mode":label,"elapsed_seconds":time.monotonic()-start,"error":str(exc),"passed":False}
                row["runs"].append(meta)
            if "full_generic" in outputs:
                baseline=outputs["full_generic"]
                for label,data in outputs.items():
                    if label=="full_generic":continue
                    try:
                        if data["cluster_count"]!=baseline["cluster_count"]:raise ValueError("Cluster count changed between trace modes")
                        comparison=compare_series(data["series"],baseline["series"],TOL)
                    except ValueError as exc:comparison={"passed":False,"error":str(exc),"coefficient_checks":0,"failure_count":0}
                    row["comparisons"].append({"mode":label,"reference_mode":"full_generic",**comparison})
                if disconnected:
                    reference,diagnostics=independent_cell_series(cfg)
                    row["independent_reference_diagnostics"]=diagnostics
                    row["independent_reference_series"]=reference
                    for label,data in outputs.items():
                        row["comparisons"].append({"mode":label,"reference_mode":"independent_dense_cell",
                            **compare_series(data["series"],reference,DENSE_TOL,True)})
                    if ("onsite" in name or "bond" in name or "moment" in name) and diagnostics["commutator_maximum_entry"]<1e-4:
                        row["coverage_error"]="Intended noncommuting source was accidentally commuting"
                if "identity" in name:
                    const=baseline["series"]["observable_per_site"]["coefficients"]
                    chi=baseline["series"]["susceptibility_per_site"]["coefficients"]
                    err=max([abs(const[0]-.37),*map(abs,const[1:]),*map(abs,chi)])
                    row["identity_probe_exact_check"]={"observable":".37 per site","susceptibility":"zero","maximum_absolute_error":err,"passed":err<=TOL}
            row["passed"]=(len(outputs)==len(MODES) and bool(row["comparisons"]) and
                all(c["passed"] for c in row["comparisons"]) and not row.get("coverage_error") and
                row.get("identity_probe_exact_check",{}).get("passed",True))
            records.append(row)
            print(json.dumps({"name":name,"order":cfg["expansion"]["order"],"passed":row["passed"],
                "engine_seconds":sum(r["elapsed_seconds"] for r in row["runs"]),
                "checks":sum(c.get("coefficient_checks",0) for c in row["comparisons"]),
                "maximum_error":max((c.get("maximum_absolute_error",0) for c in row["comparisons"]),default=None)}),flush=True)
    if not records:raise ValueError("No selected cases")
    unchanged=digest(binary.read_bytes())==bhash
    comparisons=[c for r in records for c in r["comparisons"]]
    return {"schema_version":1,"created_utc":datetime.now(timezone.utc).isoformat(),
        "binary":str(binary),"binary_sha256":bhash,"binary_unchanged_during_audit":unchanged,
        "script_sha256":digest(Path(__file__).read_bytes()),"numpy_version":np.__version__,
        "status":"passed" if unchanged and all(r["passed"] for r in records) else "failed",
        "method":"Complete-engine coefficient comparison: original full recurrence versus half powers, each with scalar-source specialization false/true and analytic path/cycle shortcuts disabled. Two additional half-power modes enable analytic shortcuts with next-path off/on. Disconnected-cell models also use an independent complete dense polynomial reference.",
        "tolerances":{"engine":TOL,"independent_dense":DENSE_TOL,"criterion":"abs(error)<=tolerance*(1+abs(reference))"},
        "limitations":["Comparisons include per-cell/per-site and thermodynamic derivatives of the same coefficients, not independent physical observations.",
            "Timing is diagnostic only; concurrent production load and small cases prevent reliable speedup claims.",
            "Chain models have no independent finite-size reference; their check is implementation equivalence.",
            "No core or production input/output is changed."],
        "records":records,"cases":len(records),"engine_invocations":sum(len(r["runs"]) for r in records),
        "total_coefficient_checks":sum(c.get("coefficient_checks",0) for c in comparisons),
        "failed_cases":sum(not r["passed"] for r in records),
        "failed_coefficients":sum(c.get("failure_count",0) for c in comparisons),
        "maximum_error":max((c.get("maximum_absolute_error",0) for c in comparisons),default=None)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary",type=Path,default=ROOT/"build/glc")
    p.add_argument("--report",type=Path,help="New immutable JSON report; refuses overwrite")
    p.add_argument("--only",action="append",help="Named case; repeat to select cases")
    p.add_argument("--timeout",type=float,default=60)
    a=p.parse_args()
    if a.report and a.report.exists():raise FileExistsError("Refusing to overwrite audit report: "+str(a.report))
    result=run(a.binary.resolve(),set(a.only) if a.only else None,a.timeout)
    if a.report:
        with a.report.open("x") as f:json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps({k:result[k] for k in ["status","cases","engine_invocations","total_coefficient_checks","failed_cases","failed_coefficients","maximum_error"]}),flush=True)
    return int(result["status"]!="passed")
if __name__=="__main__":raise SystemExit(main())
