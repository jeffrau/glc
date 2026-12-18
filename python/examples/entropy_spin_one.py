"""Spin-one square entropy continuation; illustrative order8, not a convergence claim.
Independent CCM e0=-2.32924 (Li/Bishop2012 Table3); assume C~T^2 and zero residual entropy.
Point checks do not certify a full physical branch or correct susceptibility.
"""
import argparse
import glc
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--order", type=int, default=8)
args=parser.parse_args()
cfg=glc.load_example("heisenberg_square_spin_one")
cfg.pop("observable", None)
cfg["limits"].update(max_states=59049,threads=2)
result=glc.run(cfg,order=args.order)
logz=result.log_partition()
e0=-2.32924
print("Actual logZ/entropy order:",logz.order,"e0:",e0,"alpha:",2)
for method in ["original","fractional"]:
    for m in [args.order//2-1,args.order//2,args.order//2+1]:
        l=args.order-m
        if min(l,m)<0:continue
        try:
            fit=glc.entropy_pade(logz,e0,2,l,m,regularization=method)
            point=fit.evaluate_energy(e0/2)
            print(method,f"[{l}/{m}]", "local sample T,C,s:",point.temperature,point.heat_capacity,point.entropy)
        except (ValueError,RuntimeError) as error:
            print(method,f"[{l}/{m}] rejected:",error)
