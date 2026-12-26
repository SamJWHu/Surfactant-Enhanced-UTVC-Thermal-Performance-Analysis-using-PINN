"""CPU check, including independent time/grid refinement. Run after training."""
from pathlib import Path
from time import perf_counter
import argparse
import json
import platform

import scipy
import numpy as np
from scipy.stats import qmc

from .parametric import (TIMES,DT,GRID,Plate,finite_volume,diagnostics,predict,
                         write_csv, designs, LOADS)


def direct(h,ua,cpu,gpu,air=25.,factor=1):
    c=Plate(h,ua,(cpu,gpu))
    times=np.stack([TIMES-DT/factor,TIMES],axis=1).ravel()
    ref=finite_volume(c,times=times,shape=tuple(n*factor for n in GRID),dt=DT/factor)
    if factor==1:
        # Apply the same postprocessing and gradient checks to both 3D fields.
        response=ref.rise_K.reshape((1,5,2)+GRID)/(cpu+gpu)
        return diagnostics(np.repeat(response,2,axis=0),h,ua,(cpu,gpu),air)
    return np.array([[d['FV_Tcpu_wall_mean_C'],d['FV_Tgpu_wall_mean_C']]
                     for d in ref.diagnostics[1::2]])+air-25


def bench(weights,out):
    out.mkdir(exist_ok=True,parents=True)
    with np.load(weights,allow_pickle=False) as z:
        model={k:z[k] for k in z.files}
    inputs=qmc.scale(qmc.LatinHypercube(5,seed=8927).random(110),
                     [1.2,2.592,15,30,20],[2.,4.32,35,115,35])
    def nn(*args):
        return predict(model,*args)
    rows=[]
    for i,values in enumerate(inputs):
        results={}
        row=dict(zip(['H_mm','UA_W_K','cpu_W','gpu_W','air_C'],values))
        for fn in ([direct,nn] if i%2==0 else [nn,direct]):
            start=perf_counter()
            results[fn.__name__]=fn(*values)
            row[fn.__name__+'_ms']=(perf_counter()-start)*1000
        if i>=10:
            row['wall_max_K']=np.abs(results['direct']['wall']-results['nn']['wall']).max()
            row['volume_RMSE_K']=np.mean((results['direct']['field_C']-results['nn']['field_C'])**2)**.5
            row['finite']=bool(np.isfinite(list(row.values())).all())
            rows.append(row)
    stats=dict(version=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
               system=platform.system(),machine=platform.machine(),cases=len(rows),
               nonfinite=sum(not r['finite'] for r in rows),worst_wall_K=max(r['wall_max_K'] for r in rows))
    for key in ['direct_ms','nn_ms']:
        ts=[r[key] for r in rows]
        stats[key]=dict(zip(['p50','p90','p95'],np.percentile(ts,[50,90,95])))
        stats[key]['total']=sum(ts)
    write_csv(out/'timings.csv',rows)
    (out/'timings.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(stats,flush=True)
    fine=[]
    # Fixed subset, not selected by error. No training or tuning after evaluation.
    for j,(h,u) in enumerate(designs()[2][:4]):
        p=LOADS[j]
        a=nn(h,u,*p)['wall']
        b=direct(h,u,*p)['wall']
        c=direct(h,u,*p,factor=2)
        for i,t in enumerate(TIMES):
            for k,die in enumerate(['CPU','GPU']):
                fine.append(dict(design=j,H_mm=h,UA_W_K=u,cpu_W=p[0],gpu_W=p[1],die=die,
                    time_s=t,network_C=a[i,k],FV_C=b[i,k],FV_fine_C=c[i,k],
                    abs_network_fine_K=abs(a[i,k]-c[i,k]),abs_FV_fine_K=abs(b[i,k]-c[i,k])))
        print('Refined',j+1,'of 4',flush=True)
    write_csv(out/'refinement.csv',fine)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=Path('examples/parametric/weights.npz'))
    p.add_argument('--out',type=Path,default=Path('runs/benchmark'))
    a=p.parse_args()
    bench(a.weights,a.out)
