#!/usr/bin/env python3
"""Compare varying-order rectangle supports with fixed/full wavefunction spaces."""
import argparse,copy,hashlib,json,math,subprocess,tempfile,time
from pathlib import Path
from check_rectangle_compact import cases,reject_cases,exact_chain
ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,default=ROOT/'build/glc')
    parser.add_argument('--reference-binary',type=Path)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args();binary=args.binary.resolve();records=[];all_checks=0;worst=0.
    with tempfile.TemporaryDirectory(prefix='glc-rectangle-cone-') as directory:
        path=Path(directory)/'input.json'
        def run(cfg,exe):
            path.write_text(json.dumps(cfg));start=time.monotonic()
            proc=subprocess.run([str(exe),'run',str(path)],text=True,capture_output=True)
            if proc.returncode:raise RuntimeError(proc.stderr)
            return json.loads(proc.stdout),time.monotonic()-start
        for name,cfg,qoff in cases():
            baseline_cfg=copy.deepcopy(cfg);baseline_cfg['limits'].update(compact_states=False,rectangle_order_cone=False,rectangle_real_arithmetic=False,reference_certificate=False)
            baseline,_=run(baseline_cfg,args.reference_binary.resolve() if args.reference_binary else binary)
            for compact,cone,real,certificate in [(a,b,c,d) for a in [False,True] for b in [False,True] for c in [False,True] for d in [False,True]]:
                inp=copy.deepcopy(cfg);inp['limits'].update(compact_states=compact,rectangle_order_cone=cone,rectangle_real_arithmetic=real,reference_certificate=certificate)
                data,elapsed=run(inp,binary);checks=0;error=0.
                def check(got,want,label):
                    nonlocal checks,error,all_checks,worst
                    e=abs(got-want);checks+=1;all_checks+=1;error=max(error,e);worst=max(worst,e)
                    assert math.isfinite(e) and e<=2e-12*(1+abs(want)),(name,compact,cone,real,label,got,want)
                assert data['computed_order']==baseline['computed_order']
                if data['cluster_count']:
                    screening=data['reference_screening']
                    assert screening['certified_clusters']+screening['full_diagonal_clusters']==data['cluster_count']
                    assert screening['certified_clusters']==(data['cluster_count'] if certificate else 0)
                for key,left in baseline['series'].items():
                    right=data['series'][key];assert left['known_order']==right['known_order']
                    for n,(g,w) in enumerate(zip(right['coefficients'],left['coefficients'])):check(g,w,(key,n))
                if cfg['model']['dimension']==1:
                    energy,observable=exact_chain(cfg,cfg['expansion']['order'])
                    for n,(g,w) in enumerate(zip(data['series']['energy_per_site']['coefficients'],energy)):check(g,w,('exact_energy',n))
                    if observable is not None:
                        for n,(g,w) in enumerate(zip(data['series']['observable_per_site']['coefficients'],observable)):check(g,w,('exact_Q',n))
                entries=data['largest_wavefunction_entries'];fixed=(data['computed_order']+1)*data['largest_cluster_states']
                assert entries<=fixed
                if cone and data['computed_order']>2 and data['cluster_count']:
                    assert entries<fixed,(name,entries,fixed)
                row=dict(model=name,compact_states=compact,rectangle_order_cone=cone,real_arithmetic=real,reference_certificate=certificate,checks=checks,maximum_error=error,elapsed_seconds=elapsed,largest_wavefunction_entries=entries,fixed_entries=fixed)
                records.append(row);print(json.dumps(row),flush=True)
        rejected=[]
        for name,cfg in reject_cases():
            for cone,certificate in [(a,b) for a in [False,True] for b in [False,True]]:
                inp=copy.deepcopy(cfg);inp['limits'].update(rectangle_order_cone=cone,reference_certificate=certificate);path.write_text(json.dumps(inp))
                proc=subprocess.run([str(binary),'run',str(path)],text=True,capture_output=True)
                assert proc.returncode and ('degenerate' in proc.stderr or 'unstable' in proc.stderr),(name,cone,proc.stderr)
                rejected.append(dict(model=name,cone=cone,reference_certificate=certificate,diagnostic=proc.stderr.strip()))
    report=dict(status='passed',binary=str(binary),binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),runs=len(records),checks=all_checks,maximum_error=worst,rejection_cases=rejected,records=records)
    if args.reference_binary:report['reference_binary']=str(args.reference_binary.resolve());report['reference_sha256']=hashlib.sha256(args.reference_binary.read_bytes()).hexdigest()
    if args.report:args.report.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
