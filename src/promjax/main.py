import os
import time
from collections.abc import Callable
from functools import partial

import jax.numpy as jnp
import numpy as np
from jax import jit, lax

from .fcn import get_cfl, get_hydro_initial
from .fld import time_step
from .mesh import mesh
from .param import cs, gam, get_config, hs

# Step, total steps, simulation time (s), CFL, max flow speed (km/s), elapsed (s).
SimulationProgress = Callable[[int, int, float, float, float, float], None]


@partial(jit, static_argnames=("steps",))
def _advance_steps(w, v_full, dx_full, t_current, cfg, steps):
    dt = cfg["dt"]

    def advance_one_step(_, state):
        current_w, current_t = state
        next_w = time_step(current_w, v_full, dx_full, current_t, cfg)
        return next_w, current_t + dt

    return lax.fori_loop(0, steps, advance_one_step, (w, t_current))


def run_simulation(
    params=None, save_dir=None, fn=None, *, on_progress: SimulationProgress | None = None
):

    cfg, meta = get_config(params)

    grid_size = meta["grid_size"]
    nmax = meta["nmax"]
    per = abs(meta["per"])
    fac = meta["fac"]

    if on_progress is None:
        print("Simulation Start (JAX/GPU)")
        print(f"Grid size: {grid_size}, Max steps: {nmax}")
        print(
            f"Parameters: vtop={meta['vtop']}, "
            f"vmin={cfg['vmin']}, vmax={cfg['vmax']}, "
            f"yint={meta['yint']}, a={meta['a']}"
        )

    v_full, dx_full = mesh(cfg, meta)
    current_w = get_hydro_initial(v_full, cfg)

    start_time = time.time()
    t_current = 0.0
    history = []

    for n in range(0, nmax + 1, per):
        if n:
            current_w, next_t = _advance_steps(
                current_w, v_full, dx_full, t_current, cfg, per
            )
            t_current = float(next_t)

        elapsed = time.time() - start_time
        cfl_val = float(get_cfl(current_w[0::2], v_full[0::2], t_current, dx_full[0::2], cfg))
        mv = float(jnp.max(current_w[:, 1] / current_w[:, 0]))
        if on_progress is None:
            print(
                f"Step {n:8d} | t={t_current*hs/cs:.4f} sec | "
                f"CFL={cfl_val:.4f} | Max Velocity={mv*cs/1e3:.4f} km/sec | Elapsed time={elapsed:.2f} sec"
            )
        else:
            on_progress(n, nmax, t_current * hs / cs, cfl_val, mv * cs / 1e3, elapsed)

        history.append((
            t_current,
            np.array(current_w[:, 0]),
            np.array(current_w[:, 1] / current_w[:, 0]),
            np.array(
                (gam - 1.0) * (current_w[:, 2] - 0.5 * current_w[:, 1]**2 / current_w[:, 0])
            ),
        ))

    t_data = np.array([h[0] for h in history])
    rho_data = np.array([h[1] for h in history])
    vs_data = np.array([h[2] for h in history])
    p_data = np.array([h[3] for h in history])
    v_data = np.array(v_full[2::8])

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        np.savetxt(os.path.join(save_dir, fn + "_t.csv"), t_data, delimiter=",")
        np.savetxt(os.path.join(save_dir, fn + "_rho.csv"), rho_data[:, 2::8*fac], delimiter=",")
        np.savetxt(os.path.join(save_dir, fn + "_us.csv"), vs_data[:, 2::8*fac], delimiter=",")
        np.savetxt(os.path.join(save_dir, fn + "_p.csv"), p_data[:, 2::8*fac], delimiter=",")
        np.savetxt(os.path.join(save_dir, fn + "_v.csv"), v_data[::fac], delimiter=",")
        print(f"Saved CSV files to: {save_dir}")

    return t_data, rho_data, vs_data, p_data, v_data
