"""Reduce the saved decoder to linear observables for browser inference."""
from pathlib import Path
import argparse
import json
import numpy as np
from .parametric import SHAPE, Plate, faces, VERSION


def export_model(path):
    with np.load(path,allow_pickle=False) as z:
        if str(z['version'])!=VERSION:
            raise ValueError('unexpected model')
        c=Plate(1.6,3.456,(1.,0.))
        _,_,_,cpu,gpu,bare,*_=faces(c)
        b=z['basis'].reshape((-1,)+SHAPE)
        cur=b[:,:,:,1]
        z0=cur[...,0]
        def grad(axis):
            t=np.moveaxis(cur,axis,-3)
            return sum((-2*v[...,0,:,:]+3*v[...,1,:,:]-v[...,2,:,:]).sum((-1,-2))
                       for v in [t,t[...,::-1,:,:]])
        # Keep cell averages, flux sums and time difference. Geometric factors
        # (including thickness-dependent heat capacity) are applied at inference.
        moments=np.stack([(z0*cpu).sum((-1,-2))/cpu.sum(), (z0*gpu).sum((-1,-2))/gpu.sum(),
            (cur-b[:,:,:,0]).sum((-3,-2,-1)),
            (cur[...,0,:,:]+cur[...,-1,:,:]).sum((-1,-2)),
            (cur[...,-1]+bare*z0).sum((-1,-2)),grad(-3),grad(-2),grad(-1)],axis=-1)
        return dict(id=VERSION,w=z['w'].tolist(),bias=z['bias'].tolist(),
                    projection=z['projection'].tolist(),moments=moments.tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--weights',type=Path,default=Path('examples/parametric/weights.npz'))
    a=p.parse_args()
    payload = json.dumps(export_model(a.weights), allow_nan=False, separators=(',', ':'))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(payload, encoding='utf-8')
