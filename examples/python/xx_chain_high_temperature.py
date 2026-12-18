"""XX-chain high-temperature coefficients; spin-half, J=1, default order8."""
import argparse
import glc
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--order",type=int,default=8)
parser.add_argument("--save")
args=parser.parse_args()
cfg=glc.load_example("xx_chain_high_temperature")
result=glc.run(cfg,order=args.order)
for name in result.series_names:
    if name.endswith("_per_site"):
        s=result.series(name)
        print(name,"known order",s.order,"coefficients",s.coefficients)
if args.save:result.save(args.save)
