"""After-the-fact stronger numerical baseline. Does not update the neural model."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from .parametric import H_GRID,UA_GRID,SHAPE,VERSION,designs,evaluate,summary,write_csv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('runs/parametric-data.npz'))
    p.add_argument('--out',type=Path,default=Path('runs/parametric'))
    args=p.parse_args()
    with np.load(args.cache,allow_pickle=False) as data:
        assert str(data['version'])==VERSION
        assert np.array_equal(data['design'],np.vstack(designs()))
        y=data['fields']
    d=designs()[2]
    # Interpolate the identity matrices first, then apply their tensor weights
    # to the training fields. Not-a-knot cubic spline in both inputs.
    a=CubicSpline(H_GRID,np.eye(len(H_GRID)))(d[:,0])
    b=CubicSpline(UA_GRID,np.eye(len(UA_GRID)))(d[:,1])
    pred=np.einsum('ni,nj->nij',a,b).reshape(len(d),-1)@y[:60].reshape(60,-1)
    rows=evaluate(d,pred.reshape((-1,)+SHAPE),y[80:],'holdout','cubic')
    print(summary(rows))
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/'cubic.csv',rows)
    (args.out/'cubic.json').write_text(json.dumps(summary(rows),indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
