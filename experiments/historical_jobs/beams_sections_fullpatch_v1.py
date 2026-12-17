import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

assert os.environ.get('SLURM_JOB_ID'), 'No FEM on login node'

parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=('direct','cgan'), required=True)
parser.add_argument('--shard', type=int, choices=(0,1), required=True)
args = parser.parse_args()

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt.evaluation import Evaluator
from src.core.volume_projection import project_to_target_volume

ROOT = Path('scratch/results/evaluations/beams_sections_fullpatch_v1') / args.mode
ROOT.mkdir(parents=True, exist_ok=True)
problem = BUILTIN_PROBLEMS['beams2d']()
ev = Evaluator.for_problem('beams2d', spec='beams2d/v1')
conditions = ev.resolved.conditions
reference_designs = ev.resolved.ref_designs
assert len(reference_designs) == len(conditions)
shape = tuple(problem.design_space.shape)
assert shape == (50,100)
CASES = (12,46,23)
LEVELS = (7,25,303) if args.mode == 'cgan' else (7,25,303,1003)
SEEDS = (1,) if args.mode == 'cgan' else (0,)
LATENT_IDS = range(4) if args.mode == 'cgan' else (0,)
MAX_ITER = 200
LO, HI = 1e-3,1.


def project(x, vol):
    return np.asarray(project_to_target_volume(np.clip(np.asarray(x,dtype=float),LO,HI),vol,low=LO,high=HI),dtype=np.float32).reshape(shape)


def hybrid(low, high, protect, vol):
    out = np.array(np.clip(low,LO,HI),dtype=float,copy=True)
    out[protect] = np.clip(high[protect],LO,HI)
    remaining = ~protect
    new_vol = (vol*out.size - float(out[protect].sum())) / int(remaining.sum())
    if not (LO <= new_vol <= HI):
        raise ValueError(f'Cannot preserve protected patch under volume constraint: remaining vol={new_vol}')
    out[remaining] = project_to_target_volume(out[remaining],new_vol,low=LO,high=HI)
    assert abs(float(out.mean())-vol)<3e-5
    return out.astype(np.float32)


def fourier_lowpass(design,n):
    h,w=shape
    f=np.fft.fftshift(np.fft.fft2(design))
    # Shifted radial frequencies as used by Fourier preprocessing; radius ties retained together.
    fy=np.fft.fftshift(np.fft.fftfreq(h))[:,None]
    fx=np.fft.fftshift(np.fft.fftfreq(w))[None,:]
    r=np.hypot(fy,fx)
    threshold=np.partition(r.ravel(),n-1)[n-1]
    keep = r <= (threshold+1e-14)
    reconstruction=np.fft.ifft2(np.fft.ifftshift(f*keep)).real
    return reconstruction, int(keep.sum())


def patches():
    rows = np.array_split(np.arange(shape[0]),4)
    cols = np.array_split(np.arange(shape[1]),4)
    for i,rr in enumerate(rows):
        for j,cc in enumerate(cols):
            mask=np.zeros(shape,dtype=bool)
            mask[np.ix_(rr,cc)]=True
            yield f'section_{i}_{j}',mask


if args.mode=='cgan':
    import torch as th
    from src.pipeline.train_cgan_beams2d_fourier import Generator
    th.set_num_threads(1)
    conds_tensor=th.as_tensor(ev.resolved.conditions_tensor,dtype=th.float32)
    latents=th.randn(4,100,generator=th.Generator().manual_seed(20261102))
    models={}

    def generated(coeff,seed,case,latent):
        key=(coeff,seed)
        if key not in models:
            p=Path(f'scratch/checkpoints/cgan_fourier/coeff{coeff}/seed{seed}/generator.pth')
            assert p.is_file(), p
            net=Generator(latent_dim=100,n_conds=4,design_shape=shape,generator_output_activation='identity')
            ckpt=th.load(p,map_location='cpu',weights_only=True)
            net.load_state_dict(ckpt['generator'])
            net.eval()
            models[key]=net
        with th.inference_mode():
            a=models[key](latents[latent:latent+1],conds_tensor[case:case+1])
        arr=a.detach().cpu().numpy().reshape(shape)
        return arr


def save_one(case,seed,coeff,variant,low,high,mask,cond,vol,ref,retained,latent):
    p=ROOT / f'case{case}_seed{seed}_N{coeff}_z{latent}_{variant}.npz'
    if p.is_file():
        return 'SKIP'
    if variant=='low':
        design=project(low,vol)
    elif variant=='full':
        design=project(high,vol)
    else:
        design=hybrid(low,high,mask,vol)
    assert design.shape==shape and np.isfinite(design).all()
    problem.reset()
    jstart=float(np.asarray(problem.simulate(design,config=cond)).reshape(-1)[0])
    problem.reset()
    start=time.perf_counter()
    final, history=problem.optimize(design.copy(),config={**cond,'max_iter':MAX_ITER})
    elapsed=time.perf_counter()-start
    trace=np.asarray([np.asarray(step.obj_values).reshape(-1)[0] for step in history],dtype=float)
    if not 1<=len(trace)<=MAX_ITER or not np.isfinite(trace).all():
        raise RuntimeError(f'Invalid trajectory {case} {seed} {coeff} {variant}')
    payload=dict(case=case,seed=seed,coeff=coeff,variant=variant,method=args.mode,latent_index=latent,
                 volume_target=vol,ref_objective=ref,retained_coeff=retained,
                 initial_objective=jstart,final_objective=float(trace[-1]),
                 iog=jstart-ref,fog=float(trace[-1])-ref,
                 cog=float(np.sum(trace-ref)),optimizer_seconds=elapsed,
                 iterations=len(trace),objective_values=trace,
                 solver_input_design=design,final_optimized_design=np.asarray(final,dtype=np.float32))
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**payload)
    os.replace(tmp,p)
    return f'OK steps={len(trace)} J0={jstart:.6g} Jfinal={trace[-1]:.6g} sec={elapsed:.1f}'


work=[(case,seed,level,latent) for case in CASES for seed in SEEDS for level in LEVELS for latent in LATENT_IDS]
work=[x for i,x in enumerate(work) if i%2==args.shard]
print(f'MODE={args.mode} SHARD={args.shard} groups={len(work)} max_iter={MAX_ITER}',flush=True)
for case,seed,level,latent in work:
    cond=dict(conditions[case]); vol=float(cond['volfrac'])
    assert 0.05<vol<0.8 and np.isfinite(vol)
    ref_design=np.asarray(reference_designs[case],dtype=float).reshape(shape)
    assert np.isfinite(ref_design).all()
    problem.reset()
    ref=float(np.asarray(problem.simulate(ref_design,config=cond)).reshape(-1)[0])
    if args.mode=='direct':
        high=ref_design
        low,retained=fourier_lowpass(ref_design,level)
    else:
        high=generated(5000,seed,case,latent)
        low=generated(level,seed,case,latent)
        retained=level
    for variant,mask in [('low',None),('full',None),*list(patches())]:
        # Baseline 'full' appears at every N; save once per low-N comparison for pairing.
        try:
            outcome=save_one(case,seed,level,variant,low,high,mask,cond,vol,ref,retained,latent)
            print(f'{case=} {seed=} {level=} {variant}: {outcome}',flush=True)
        except Exception:
            traceback.print_exc()
            # Fail fast rather than silently reporting a biased subset.
            sys.exit(1)
print(f'TASK SUCCESS mode={args.mode} shard={args.shard}',flush=True)
