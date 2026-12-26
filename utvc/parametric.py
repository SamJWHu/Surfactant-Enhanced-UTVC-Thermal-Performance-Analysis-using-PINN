"""Parameterized discrete physics-informed neural network for the effective plate.
The network maps (H, UA) to POD coefficients of two unit responses on a 3D grid.
Only the final layer is trainable. TensorFlow solves a regularized linear problem
with FV energy residuals. No use of the legacy continuous PINN weights.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import qmc

from .config import Config
from .reference import _footprint, finite_volume

GRID = (32, 16, 5)
DT = 0.25
TIMES = np.array([1., 5., 10., 30., 60.])
LOADS = [(30, 50), (35, 115), (20, 90), (25, 40)]
H_GRID = np.linspace(1.2, 2., 6)
UA_GRID = np.linspace(2.592, 4.32, 10)
VERSION = 'utvc-dpinn-0.1'
SHAPE = (2, 5, 2) + GRID  # unit heater, output time, [previous, current], x,y,z


class Plate(Config):
    """Change watts while retaining both chip footprints even when one is off."""
    def __init__(self, h, ua, watts):
        object.__setattr__(self, 'watts', watts)
        super().__init__(H=h/1000, h_side=ua/(2*.024*h/1000), case='water', fill=.5)

    @property
    def P_cpu(self):
        return self.watts[0]

    @property
    def P_gpu(self):
        return self.watts[1]


def validate(h, ua, cpu, gpu, air):
    for name, value, low, high in [
        ('H_mm', h, 1.2, 2.), ('UA_W_K', ua, 2.592, 4.32), ('cpu_W', cpu, 15, 35),
        ('gpu_W', gpu, 30, 115), ('air_C', air, 20, 35)]:
        if (isinstance(value, (bool,np.bool_)) or
                not isinstance(value, (int,float,np.number)) or not np.isrealobj(value)
                or not math.isfinite(value) or not low <= value <= high):
            raise ValueError(f'{name}: outside demonstration range [{low}, {high}]')


def designs():
    """Split designs before creating any time or load variants."""
    train = np.array([(h,u) for h in H_GRID for u in UA_GRID])
    other = qmc.LatinHypercube(d=2, seed=26122026).random(40)
    other = qmc.scale(other, [1.2,2.592], [2.,4.32])
    return train, other[:20], other[20:]


def unit_solutions(h, ua):
    # One extra snapshot per checkpoint provides an independent temporal difference.
    t = np.stack([TIMES-DT, TIMES], axis=1).ravel()
    return np.stack([finite_volume(Plate(h, ua, watts),times=t,shape=GRID,dt=DT).rise_K
                     for watts in [(1,0),(0,1)]]).reshape(SHAPE)


def create_data(path):
    design = np.vstack(designs())
    result = np.empty((len(design),)+SHAPE)
    start = time.perf_counter()
    for i,(h,ua) in enumerate(design):
        result[i]=unit_solutions(h,ua)
        if i%10==9:
            print('Solved',i+1,'geometries',flush=True)
    np.savez(path,design=design,fields=result,version=VERSION,elapsed=time.perf_counter()-start)


def faces(cfg):
    nx,ny,nz=GRID
    dx,dy,dz=cfg.L/nx,cfg.W/ny,cfg.H/nz
    cpu,gpu=(_footprint(r,nx,ny) for r in (cfg.cpu,cfg.gpu))
    bare=np.clip(1-cpu-gpu,0,1)
    gx=dy*dz/(1/cfg.h_side+dx/(2*cfg.k_xy))
    gz=dx*dy/(1/cfg.h_z+dz/(2*cfg.k_z))
    return dx,dy,dz,cpu,gpu,bare,gx,gz


def residual(fields, cfg):
    """M dT/dt + sum of outward conduction and film fluxes, before subtracting source (W)."""
    dx,dy,dz,_,_,bare,gx,gz=faces(cfg)
    v=fields[...,1,:,:,:]
    out=cfg.rho_cp*dx*dy*dz*(v-fields[...,0,:,:,:])/DT
    for axis,g in [(-3,cfg.k_xy*dy*dz/dx),(-2,cfg.k_xy*dx*dz/dy),(-1,cfg.k_z*dx*dy/dz)]:
        a=np.moveaxis(v,axis,-1)
        b=np.moveaxis(out,axis,-1)
        flux=(a[...,:-1]-a[...,1:])*g
        b[...,:-1]+=flux
        b[...,1:]-=flux
    out[...,0,:,:]+=gx*v[...,0,:,:]
    out[...,-1,:,:]+=gx*v[...,-1,:,:]
    out[...,0]+=gz*bare*v[...,0]
    out[...,-1]+=gz*v[...,-1]
    return out


def source(cfg):
    _,_,_,cpu,gpu,*_=faces(cfg)
    src=np.zeros((2,len(TIMES))+GRID)
    src[0,:,:,:,0]=cpu/cpu.sum()
    src[1,:,:,:,0]=gpu/gpu.sum()
    return src


def features(d, w, bias):
    d=np.atleast_2d(d)
    x=(d-[1.6,3.456])/[.4,.864]
    return np.column_stack([np.ones(len(x)), x, 1/d, np.tanh(x@w+bias)])


def diagnostics(fields,h,ua,power,air=25.):
    """Compute BC balance AND a separate one-sided gradient estimate on all faces.
    Do not equate the finite-grid gradient estimate with continuous AD at a flux jump.
    """
    cfg=Plate(h,ua,power)
    dx,dy,dz,cpu,gpu,bare,gx,gz=faces(cfg)
    paired=np.einsum('i,itjxyz->tjxyz',power,fields)
    cur=paired[:,1]
    tc=air+(cur[:,:,:,0]*cpu).sum((1,2))/cpu.sum()+cfg.q_cpu*dz/(2*cfg.k_z)
    tg=air+(cur[:,:,:,0]*gpu).sum((1,2))/gpu.sum()+cfg.q_gpu*dz/(2*cfg.k_z)
    storage=cfg.rho_cp*dx*dy*dz*(cur-paired[:,0]).sum((1,2,3))/DT
    film=np.stack([gx*cur[:,0].sum((1,2)),gx*cur[:,-1].sum((1,2)),
                   np.zeros(len(TIMES)),np.zeros(len(TIMES)),
                   gz*(cur[:,:,:,0]*bare).sum((1,2))-sum(power),gz*cur[:,:,:,-1].sum((1,2))],axis=1)
    grad=[]
    # Quadratic through centers at 0.5,1.5,2.5 cell widths, evaluated at the wall.
    for axis,g in [(1,cfg.k_xy*dy*dz/dx),(2,cfg.k_xy*dx*dz/dy),(3,cfg.k_z*dx*dy/dz)]:
        a=np.moveaxis(cur,axis,1)
        for b in (a,a[:,::-1]):
            grad.append(g*(-2*b[:,0]+3*b[:,1]-b[:,2]).sum((1,2)))
    grad=np.stack(grad,axis=1)
    local=residual(paired,cfg)-np.einsum('i,itxyz->txyz',power,source(cfg))
    return dict(wall=np.stack([tc,tg],axis=1), storage=storage, film=film, gradient=grad,
                bc_pct=100*np.abs(film.sum(axis=1)+storage)/sum(power),
                grad_pct=100*np.abs(grad.sum(axis=1)+storage)/sum(power),
                local_l1_pct=100*np.abs(local).sum(axis=(1,2,3))/sum(power),
                field_C=cur+air)


def train(d, fields):
    """Least-squares PINN. Freeze the nonlinear hidden features, train the POD readout.
    A normal matrix assembled from local and global energy residuals is small enough
    to solve in float64. Collocation sites do not depend on validation/test data.
    """
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    x=fields.reshape(len(d),-1)
    u,s,v=np.linalg.svd(x,full_matrices=False)
    basis=v[:14]
    target=u[:,:len(basis)]*s[:len(basis)]
    rng=np.random.default_rng(101)
    w=rng.normal(0,.48,size=(2,27))
    bias=rng.uniform(-1.,1.,w.shape[1])
    # Whiten *training* features to avoid squaring poor conditioning.
    raw=features(d,w,bias)
    _,sv,vt=np.linalg.svd(raw,full_matrices=False)
    transform=vt.T/sv
    phi=raw@transform
    k,m=phi.shape[1],len(basis)
    # Data objective is sum of squared field errors in K/W divided by field count.
    data_lhs=np.kron(phi.T@phi,np.eye(m))/x.size
    data_rhs=(phi.T@target).ravel()/x.size
    # Forward operator on POD modes, sampled in parameter space.
    points=qmc.scale(qmc.LatinHypercube(d=2,seed=2001).random(96),[1.2,2.592],[2.,4.32])
    lhs=np.zeros_like(data_lhs)
    rhs=np.zeros_like(data_rhs)
    for (h,ua),vec in zip(points,features(points,w,bias)@transform):
        c=Plate(h,ua,(1,0))
        # 1W source, normalized by total heat. Each volume contributes its local W.
        a=residual(basis.reshape((m,)+SHAPE),c).reshape(m,10,-1)
        b=source(c).reshape(10,-1)
        ar=a.reshape(m,-1)
        ag=a.sum(-1)
        scale=1/(10*len(points))
        gram=scale*(ar@ar.T+ag@ag.T)
        cross=scale*(ar@b.ravel()+ag@b.sum(-1))
        lhs+=np.kron(np.outer(vec,vec),gram)
        rhs+=np.outer(vec,cross).ravel()
    def fit(weight):
        mat=data_lhs+weight*lhs
        mat=(mat+mat.T)/2+np.eye(len(mat))*1e-15
        coeff=tf.linalg.solve(tf.constant(mat),tf.constant((data_rhs+weight*rhs)[:,None]))
        tf.debugging.assert_all_finite(coeff,'nonfinite neural readout')
        return dict(w=w,bias=bias,projection=transform@coeff.numpy().reshape(k,m),
                    basis=basis,version=VERSION,physics_weight=weight)
    return {weight:fit(weight) for weight in (0.,.01,.1,1.)}


def decode(model,d):
    if str(model['version'])!=VERSION:
        raise ValueError('wrong model version')
    coeff=features(d,model['w'],model['bias'])@model['projection']
    out=(coeff@model['basis']).reshape((-1,)+SHAPE)
    if not np.isfinite(out).all():
        raise ValueError('nonfinite response')
    return out


def predict(model,h,ua,cpu,gpu,air=25.):
    validate(h,ua,cpu,gpu,air)
    fields=decode(model,[[h,ua]])[0]
    return diagnostics(fields,h,ua,(cpu,gpu),air)


def evaluate(d,forecast,truth,split,method):
    rows=[]
    for j,((h,ua),pred,ref) in enumerate(zip(d,forecast,truth,strict=True)):
        for p in LOADS:
            a,b=(diagnostics(x,h,ua,p) for x in [pred,ref])
            e=a['wall']-b['wall']
            rows.append(dict(split=split,design=j,method=method,H_mm=h,UA_W_K=ua,
                cpu_W=p[0],gpu_W=p[1],max_abs_wall_K=np.abs(e).max(),
                max_under_K=max(0.,-e.min()),volume_RMSE_K=np.mean((a['field_C']-b['field_C'])**2)**.5,
                max_film_balance_pct=a['bc_pct'].max(),max_local_L1_pct=a['local_l1_pct'].max(),
                max_one_sided_balance_pct=a['grad_pct'].max(),
                max_FV_one_sided_balance_pct=b['grad_pct'].max(),
                max_face_gradient_error_W=np.abs(a['gradient']-b['gradient']).max()))
    return rows


def summary(rows):
    e=np.array([r['max_abs_wall_K'] for r in rows])
    return dict(cases=len(rows),p50_wall_K=np.median(e),p90_wall_K=np.percentile(e,90),
                p95_wall_K=np.percentile(e,95),worst_wall_K=e.max(),
                worst_underestimate_K=max(r['max_under_K'] for r in rows),
                worst_volume_RMSE_K=max(r['volume_RMSE_K'] for r in rows),
                worst_local_L1_pct=max(r['max_local_L1_pct'] for r in rows),
                worst_film_pct=max(r['max_film_balance_pct'] for r in rows),
                worst_one_sided_pct=max(r['max_one_sided_balance_pct'] for r in rows),
                worst_FV_one_sided_pct=max(r['max_FV_one_sided_balance_pct'] for r in rows),
                worst_face_gradient_error_W=max(r['max_face_gradient_error_W'] for r in rows))


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


def experiment(cache,out):
    out.mkdir(exist_ok=True,parents=True)
    if not cache.exists():
        create_data(cache)
    d,dv,dt=designs()
    with np.load(cache,allow_pickle=False) as data:
        if str(data['version'])!=VERSION or not np.array_equal(np.vstack([d,dv,dt]),data['design']):
            raise ValueError('invalid cache or split')
        y=data['fields']
        elapsed=float(data['elapsed'])
    if y.shape!=(100,)+SHAPE or not np.isfinite(y).all():
        raise ValueError('invalid fields')
    start=time.perf_counter()
    models=train(d,y[:60])
    training=time.perf_counter()-start
    report={'version':VERSION,'dataset_seconds':elapsed,'fit_seconds_including_tf_import':training,
            'validation':{},'holdout':{}}
    for weight,net in models.items():
        rows=evaluate(dv,decode(net,dv),y[60:80],'validation',str(weight))
        report['validation'][weight]=summary(rows)
    # Choose among physics-informed fits on validation only. Keep zero as ablation.
    best=min((w for w in models if w>0),key=lambda w: report['validation'][w]['p95_wall_K'])
    report['chosen_weight']=best
    np.savez_compressed(out/'weights.npz',**models[best])
    interp=RegularGridInterpolator((H_GRID,UA_GRID),y[:60].reshape((6,10)+SHAPE))
    rows=[]
    for name,fields in [('physics',decode(models[best],dt)),('data_only',decode(models[0.],dt)),
                        ('bilinear',interp(dt))]:
        res=evaluate(dt,fields,y[80:],'holdout',name)
        rows.extend(res)
        report['holdout'][name]=summary(res)
    write_csv(out/'holdout.csv',rows)
    write_csv(out/'designs.csv',[dict(index=i,split='train' if i<60 else 'validation' if i<80 else 'holdout',
        H_mm=h,UA_W_K=u) for i,(h,u) in enumerate(np.vstack([d,dv,dt]))])
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report['holdout'],indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['train','predict'])
    p.add_argument('--cache',type=Path,default=Path('runs/parametric-data.npz'))
    p.add_argument('--weights',type=Path,default=Path('examples/parametric/weights.npz'))
    p.add_argument('--out',type=Path,default=Path('runs/parametric'))
    for name,value in [('h',1.6),('ua',3.456),('cpu',30.),('gpu',50.),('air',25.)]:
        p.add_argument('--'+name,type=float,default=value)
    a=p.parse_args()
    if a.action=='train':
        a.cache.parent.mkdir(parents=True,exist_ok=True)
        experiment(a.cache,a.out)
        return
    with np.load(a.weights,allow_pickle=False) as archive:
        model={key: archive[key] for key in archive.files}
    result=predict(model,a.h,a.ua,a.cpu,a.gpu,a.air)
    a.out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for j,t in enumerate(TIMES):
        r=dict(time_s=t,H_mm=a.h,UA_W_K=a.ua,cpu_W=a.cpu,gpu_W=a.gpu,air_C=a.air,
               cpu_wall_C=result['wall'][j,0],gpu_wall_C=result['wall'][j,1],
               Qstorage_W=result['storage'][j],film_pct=result['bc_pct'][j],
               FD_gradient_pct=result['grad_pct'][j],cell_L1_pct=result['local_l1_pct'][j])
        for i,side in enumerate(('left','right','y0','y1','bottom','top')):
            for field in ['film','gradient']:
                r[field+'_'+side+'_W']=result[field][j,i]
        rows.append(r)
        print(f"{t:4.0f}s  CPU {r['cpu_wall_C']:.3f} C  GPU {r['gpu_wall_C']:.3f} C  "
              f"film {r['film_pct']:.3f}%  FD {r['FD_gradient_pct']:.3f}%")
    write_csv(a.out/'prediction.csv',rows)
    np.savez_compressed(a.out/'field.npz',time_s=TIMES,T_C=result['field_C'])


if __name__=='__main__':
    main()
