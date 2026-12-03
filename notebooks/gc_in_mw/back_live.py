#!/usr/bin/env python3
"""The live arm's start point: today's GCs integrated BACK through the N-body galaxy itself (one card).

prepare.py integrates today's orbits back in the agama potential, the live galaxy's
smooth mean field. The N-body realisation is not that potential (at 1e6 its field along
Pal 5's orbit differs by 1.5 % median, ``field_check.py``), and a live run started at
the agama back point ended 2.6 kpc from Pal 5's observed position. This script makes the
back-integration use the same potential the live run goes forward in: the N-body galaxy.

Time reversal by a velocity flip. The runner's KDK leapfrog is time-symmetric, so
integrating ``(x, -v)`` forward by T and flipping the velocities again is integrating
``(x, v)`` backward by T. The galaxy (gcmw.load_galaxy: recentred, Milky-Way sense) and
one massless tracer per cluster at today's position are flipped and run forward with the
galaxy-only ProductionRunner at the live run's dt, softening and span (whole segments of
--steps). At the end the flipped-back state is

  galaxy_back.npz   the galaxy --t-gyr ago (a4 layout: state0, mass, component, meta);
                    ``run_live.py --back-live DIR`` starts the forward run from it
  back_live.json    the tracers' back points (x, v): the clusters' start points, plus
                    the agama back point and their offset
  track.jsonl       the tracers at every segment edge (the reversed run's own frame:
                    time runs backward, velocities are flipped)

Run forward from ``galaxy_back.npz``, the galaxy retraces its reversed path only in its
mean field: N-body chaos (and float32) decorrelates the particles, so the forward orbit
returns near, not exactly to, today's position (the live run measures how near).

Outputs are resumable (rerun the same command; it continues from restart.npz).

usage (GPU, through mn-scratch/bin/on-free-card):
  python back_live.py --galaxy mw_1000000.npz --prepare runs/prepare --out runs/back_live
  CPU small mode: add --small (galaxy 5000, segments of 5 steps; prepare.py --live-steps 5)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time

try:  # let py-spy attach (watchdogs read the stack before they kill)
    ctypes.CDLL(None).prctl(0x59616D61, ctypes.c_ulong(-1), 0, 0, 0)
except Exception:  # noqa: BLE001
    pass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gcmw  # noqa: E402

TRACER_MASS = 1e-10
"""The tracers' mass, as a fraction of the lightest galaxy particle's (positive: no zero-mass tree cells)."""


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--galaxy", required=True)
    p.add_argument("--n", type=int, default=None, help="galaxy subsample (default: the whole file)")
    p.add_argument("--prepare", required=True, help="prepare.py's output dir (today's positions, the span)")
    p.add_argument("--t-gyr", type=float, default=None, help="span (default: prepare's)")
    p.add_argument("--dt", type=float, default=1e-3, help="the live run's dt")
    p.add_argument("--steps", type=int, default=100, help="steps per segment (the live run's)")
    p.add_argument("--restart-every", type=int, default=2)
    p.add_argument("--eps-g", type=float, default=None, help="galaxy softening (default 0.01 (N / 1e6)^(-1/3))")
    p.add_argument("--small", action="store_true", help="CPU small mode: galaxy 5000, segments of 5 steps")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.small:
        a.n = a.n or 5000  # the span stays prepare's (run_live --small --back-live and run_static --small use it)
        a.steps = min(a.steps, 5)
        a.restart_every = 1
    return a


def main(argv=None):
    a = parse(argv)
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from jaccpot.production import ProductionRunner, SegmentConfig
    from odisseo import globular_clusters as gc

    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    with open(os.path.join(a.prepare, "prepare.json")) as fh:
        prep = json.load(fh)
    names = prep["names"]
    x_now, v_now = np.array(prep["today"]["x"]), np.array(prep["today"]["v"])
    K = len(names)
    t_gyr = a.t_gyr if a.t_gyr is not None else prep["t_gyr"]
    T = t_gyr * 1e3 / gcmw.TIME_MYR
    num_steps = max(1, int(round(T / a.dt / a.steps))) * a.steps  # run_live.py's span exactly

    xg, mg, meta, comp = gcmw.load_galaxy(a.galaxy, a.n, return_component=True)
    N = len(mg)
    eps_g = a.eps_g or 0.01 * (N / 1e6) ** (-1.0 / 3.0)
    m_tr = TRACER_MASS * float(mg.min())
    # the reversed run: the galaxy and the tracers with flipped velocities, run forward
    x0 = np.concatenate([xg[:, 0], x_now])
    v0 = -np.concatenate([xg[:, 1], v_now])
    masses = np.concatenate([mg, np.full(K, m_tr)])
    gal, _, settings = gc.build_solvers(eps_g, eps_g)
    config = dict(names=names, K=K, N_galaxy=N, galaxy=os.path.abspath(a.galaxy), galaxy_meta=meta, n=a.n,
                  prepare=os.path.abspath(a.prepare), t_gyr=t_gyr, num_steps=num_steps, dt=a.dt,
                  steps_per_segment=a.steps, eps_g=eps_g, tracer_mass=m_tr, backend=jax.default_backend(),
                  device=str(jax.devices()[0]), settings=str(settings),
                  cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
    gcmw.write_json(os.path.join(a.out, "run.json"), config)
    print(f"[back] K={K} N={N:,} eps_g={eps_g:.4g} steps={num_steps} dt={a.dt} T={num_steps * a.dt:.4f} "
          f"backend={jax.default_backend()}", flush=True)

    track_path = os.path.join(a.out, "track.jsonl")

    def finish(st, step, t):
        """The flipped-back state at the end: galaxy_back.npz + back_live.json."""
        gx, gv = st[:N, 0].astype(np.float64), -st[:N, 1].astype(np.float64)
        tx, tv = st[N:, 0].astype(np.float64), -st[N:, 1].astype(np.float64)
        # recentre on the galaxy (its momentum is conserved to round-off, its centre drifts a little), so
        # run_live's load_galaxy -- which recentres again -- leaves the galaxy and the back points together
        com_x = (mg[:, None] * gx).sum(0) / mg.sum()
        com_v = (mg[:, None] * gv).sum(0) / mg.sum()
        gx, gv, tx, tv = gx - com_x, gv - com_v, tx - com_x, tv - com_v
        meta_out = dict(meta, milky_way_sense_applied=True, time_reversed=dict(
            from_galaxy=os.path.abspath(a.galaxy), t_gyr=t_gyr, steps=step, dt=a.dt, eps_g=eps_g,
            com_shift_removed=dict(x=com_x, v=com_v), note="back_live.py: the galaxy integrated back by t_gyr"))
        np.savez(os.path.join(a.out, "galaxy_back.npz"), state0=np.stack([gx, gv], 1).astype(np.float32),
                 mass=mg.astype(np.float32), component=np.asarray(comp),
                 meta=json.dumps(meta_out, default=gcmw._jsonable))
        xb_agama = np.array(prep["back"]["x"])
        rec = dict(names=names, t_gyr=t_gyr, T_code=t, steps=step, dt=a.dt, eps_g=eps_g, N_galaxy=N,
                   galaxy=os.path.abspath(a.galaxy), galaxy_back=os.path.abspath(os.path.join(a.out, "galaxy_back.npz")),
                   today=dict(x=x_now, v=v_now), back=dict(x=tx, v=tv),
                   back_agama=dict(x=xb_agama, v=np.array(prep["back"]["v"])),
                   back_offset_nbody_vs_agama_kpc=np.linalg.norm(tx - xb_agama, axis=1) * gcmw.KPC,
                   galaxy_com_shift=dict(x=com_x, v=com_v))
        gcmw.write_json(os.path.join(a.out, "back_live.json"), rec)
        print(f"[back] {names}: N-body back point {tx.tolist()} ({rec['back_offset_nbody_vs_agama_kpc']} kpc from "
              f"the agama one)", flush=True)

    def on_edge(e):
        st = e.state_host()
        row = dict(segment=e.segment, step=e.step, time=e.time, wall_s=e.wall_s, retries=e.retries,
                   x=st[N:, 0], v=st[N:, 1],
                   momentum_drift=(e.diagnostics or {}).get("momentum_drift"),
                   energy_drift=(e.diagnostics or {}).get("energy_drift"))
        with open(track_path, "a") as fh:
            fh.write(json.dumps(row, default=gcmw._jsonable) + "\n")
        if e.step >= num_steps:
            finish(st, e.step, e.time)
        print(f"[edge] seg {e.segment} step {e.step} t {e.time:.4f} tracer r "
              f"{np.linalg.norm(st[N:, 0], axis=1).round(4).tolist()} wall {e.wall_s:.1f}", flush=True)

    restart = os.path.join(a.out, "restart.npz")
    seg = SegmentConfig(steps=a.steps, diagnostics_every=1, diagnostics_every_energy=0,
                        restart_every=a.restart_every, restart_path=restart, domain_guard="off")
    runner = ProductionRunner(gal, settings=settings, segment=seg, callbacks=[on_edge])
    if os.path.exists(restart):
        print(f"[back] continuing from {restart}", flush=True)
        res = runner.run(dt=a.dt, num_steps=num_steps, restart_from=restart)
    else:
        state = jnp.stack([jnp.asarray(x0, jnp.float32), jnp.asarray(v0, jnp.float32)], 1)
        res = runner.run(state, jnp.asarray(masses, jnp.float32), dt=a.dt, num_steps=num_steps)
    runner.save_restart(restart)
    if not os.path.exists(os.path.join(a.out, "back_live.json")):
        raise SystemExit("the last edge did not write back_live.json")
    done = dict(step=res.step, time=res.time, wall_s=time.time() - t_start, restored=res.restored)
    gcmw.write_json(os.path.join(a.out, "done.json"), done)
    print("[done]", json.dumps(done, default=gcmw._jsonable), flush=True)


if __name__ == "__main__":
    main()
