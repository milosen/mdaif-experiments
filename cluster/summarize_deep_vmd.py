"""Summarize deep_vmd studies: task return of the last 300 episodes per run, and the late VMD metrics.

Run on Raven inside the image, from /ptmp/$USER/mdpo/deep_vmd:
  apptainer exec -B /ptmp ~/containers/deep_vmd.sif python ~/workspace/mdaif-experiments/cluster/summarize_deep_vmd.py sapo main ...
Each argument is a study directory with <variant>/s<seed>/ runs. The VMD metrics are the mean of the last 20 logged values.
"""
import sys, glob, os, numpy as np
from collections import defaultdict
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
tags = ['vmd/coverage','vmd/state_entropy','vmd/L','vmd/kl','vmd/eta_bar','vmd/early_rate','vmd/bandwidth']
rows = defaultdict(list)
for study in sys.argv[1:]:
    for run in sorted(glob.glob(f'{study}/*/s*')):
        var = os.path.relpath(os.path.dirname(run), os.path.dirname(study))
        r = np.load(f'{run}/ep_rewards_hist.npy'); l = np.load(f'{run}/ep_lengths_hist.npy')
        last = r[-300:]
        d = dict(seed=os.path.basename(run), ret=last.mean(), best=max(np.convolve(r, np.ones(300)/300, 'valid')) if len(r)>=300 else r.mean(),
                 len=l[-300:].mean(), n=len(r))
        ev = glob.glob(f'{run}/tb/events*')
        if ev:
            ea = EventAccumulator(ev[0], size_guidance={'scalars': 0}); ea.Reload()
            have = ea.Tags()['scalars']
            for t in tags:
                if t in have:
                    v = [e.value for e in ea.Scalars(t)][-20:]
                    d[t.split('/')[1]] = float(np.mean(v))
        rows[var].append(d)
for var, ds in rows.items():
    rets = ' '.join(f"{d['ret']:.0f}" for d in ds)
    extra = ' '.join(f"{k}={np.mean([d[k] for d in ds if k in d]):.3g}" for k in ['coverage','state_entropy','L','kl','eta_bar','early_rate'] if any(k in d for d in ds))
    print(f"{var:34s} ret[{rets}] mean={np.mean([d['ret'] for d in ds]):.0f} len={np.mean([d['len'] for d in ds]):.0f} | {extra}")
