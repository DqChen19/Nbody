"""
TRAPPIST-1 transit-timing fit + nested sampling (jaxns), single script for the cluster (Hyak).

Steps
  1. Levenberg-Marquardt fit of (m, P, t0, e cos w, e sin w) for all 7 planets  -> el_fit, Fisher cov
     (cached in OUTDIR/lm_fit.npz so a resumed job reuses the exact same proposal)
  2. short likelihood benchmark (throughput + run-time estimate)
  3. nested sampling with a Gaussian proposal around el_fit (INFL x Fisher width),
     checkpointed to OUTDIR/checkpoint so a job that hits its wall time can be resumed
  4. save results.pkl, posterior.npz, nestsmp.npy and diagnostic plots in OUTDIR

Run from anywhere:  python Trappist_1_sampling.py --outdir ns_trappist1 [--infl 7 --workers 32 ...]
Exit code 0 = finished.
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")          # headless compute nodes: never open a window

import sys
import argparse
import time
import threading
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))                       # find ./src no matter where the job is launched

import numpy as np
import src
from src import Integrator, Integrator_no_grad, State, get_default_ICs
from src.ics.initial_conditions import ElementsIC
from src.integrator.timing import calc_dtdelements
from src.parallel import map_parallel
import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap
from jaxns.model import Model
from jaxns.core import NestedSampler
from jaxns.priors import Prior
from jaxns.results import NestedSamplerResults
from jaxns.constrained_sampler import UniDimSliceSampler
from tensorflow_probability.substrates import jax as tfp
import psutil
from tqdm.auto import tqdm

tfpd = tfp.distributions

# ----------------------------------------------------------------------------------------------
# Command line / environment
# ----------------------------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--system", default="trappist-1", choices=["trappist-1", "kepler-51"])
ap.add_argument("--outdir", default=None, help="default: ns_trappist1 / ns_kep51_script")
ap.add_argument("--workers", type=int,
                default=int(os.environ.get("SLURM_CPUS_PER_TASK", len(os.sched_getaffinity(0)))),
                help="threads evaluating the likelihood (default: SLURM_CPUS_PER_TASK)")
ap.add_argument("--infl", type=float, default=7.0, help="proposal width in units of the Fisher sigma")
ap.add_argument("--nlive", type=int, default=None, help="jaxns root_allocation_degree (default 30*D)")
ap.add_argument("--num-slices", type=int, default=None, help="slice steps per replacement (default 5*D)")
ap.add_argument("--width", type=int, default=None, help="jaxns replacement_width = batch size (default 10*D)")
ap.add_argument("--no-phantom", action="store_true", help="do not keep phantom samples (less memory)")
ap.add_argument("--no-fast-kick", action="store_true",
                help="Kepler-solve planet-planet pairs too (slower, matches the LM-fit integrator exactly)")
ap.add_argument("--ckpt-cadence", type=float, default=1800.0, help="seconds between checkpoints")
ap.add_argument("--h-ns", type=float, default=None,
                help="integrator step for the NS likelihood (default: same as LM fit, 0.06; 0.09 tested OK)")
ap.add_argument("--cov-file", default=None,
                help="npz with 'samples' (N, NFREE) or 'mean'+'cov' from a pilot run (HMC/NS) to build the "
                     "proposal instead of the Fisher matrix; order per planet b..h: m, P, t0, ecosw, esinw")
ap.add_argument("--n-bench", type=int, default=0, help="likelihood calls in the benchmark (0 = 4*workers)")
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--bench-only", action="store_true", help="stop after the likelihood benchmark")
args = ap.parse_args()

N_WORKERS = max(1, args.workers)
if args.outdir is None:
    args.outdir = {"trappist-1": "ns_trappist1", "kepler-51": "ns_kep51_script"}[args.system]
OUT = (ROOT / args.outdir) if not Path(args.outdir).is_absolute() else Path(args.outdir)
OUT.mkdir(parents=True, exist_ok=True)
CKPT = OUT / "checkpoint"
print(f"jax {jax.__version__}, devices {jax.devices()}, workers {N_WORKERS}, output -> {OUT}", flush=True)

# ----------------------------------------------------------------------------------------------
# Data and model
# ----------------------------------------------------------------------------------------------
FREE = [0, 1, 2, 3, 4]                         # fit m, P, t0, e cosω, e sinω of each planet (ElementsIC index)
JCOL = {0: 6, 1: 0, 2: 1, 3: 2, 4: 3}          # dtdelements element axis

base = get_default_ICs(args.system)
H = np.asarray(base.epsilon)                   # hierarchy matrix
el_default = np.array(base.elements)

if args.system == "trappist-1":
    TOFF = 7300.0                              # times are stored as BJD - 2450000 - TOFF
    d = np.genfromtxt(ROOT / "Examples" / "T1_timings_20191203.txt", delimiter=",")
    planet, epoch, tobs, terr = d[:, 0].astype(int), d[:, 1].astype(int), d[:, 2] - TOFF, d[:, 3]
    el_default[1:, 2] -= TOFF
    t0   = 7257.93115525 - TOFF                # start before the first transit
    tmax = 8790.0 - TOFF - t0                  # integrate past the last observed transit
    h    = 0.0600
    LM_MAX_ITER = 30
else:                                          # kepler-51 (as in kep51_ttv.ipynb)
    d = np.genfromtxt(ROOT / "Examples" / "kep51_transit_times.txt")   # tnum tc tcerr dnum planum
    planet, epoch, tobs, terr = d[:, 4].astype(int), d[:, 0].astype(int), d[:, 1], d[:, 2]
    el_default[1:, 5] = np.pi / 2              # edge-on
    t0   = 155.0
    tmax = 2950.0 - t0
    h    = 1.8
    LM_MAX_ITER = 300

n_body = len(el_default)
NPL = n_body - 1
NAMES = list("bcdefgh")[:NPL]
NFREE = NPL * len(FREE)                        # 35 (TRAPPIST-1) or 15 (Kepler-51) sampled parameters
print(f"system {args.system}: {NPL} planets, {NFREE} free parameters", flush=True)

print(f"integration time {tmax:.2f} d, step {h:.4f} d ({int(round(tmax / h))} steps), "
      f"{len(tobs)} transits", flush=True)

intr = Integrator.default(h=h, t0=t0, tmax=tmax)
Intr_no_grad = Integrator_no_grad.default(h=h, t0=t0, tmax=tmax)
tt_template = src.create_transit_timing(tmax=tmax, ic=ElementsIC(t0, H, el_default))


def model_grad(el):
    """Transit times (n, ntt), counts (n,) and d(times)/d(elements) (n, ntt, 7, n)."""
    s, tt = intr(State.from_ic(ElementsIC(t0, H, el)), tt_template)
    tt = calc_dtdelements(s, tt)
    return np.asarray(tt.tt), np.asarray(tt.count), np.asarray(tt.dtdelements)


def model_no_grad(el):
    """Transit times (n, ntt), counts (n,)"""
    s, tt = Intr_no_grad(State.from_ic(ElementsIC(t0, H, el)), tt_template)
    return np.asarray(tt.tt), np.asarray(tt.count)

def residuals_and_jacobian(el):
    T, C, D = model_grad(el)
    if not np.all(k < C[planet]):
        return None, None
    r = (tobs - T[planet, k]) / terr
    J = np.stack([D[planet, k, JCOL[e], b] for b in range(1, NPL + 1) for e in FREE], axis=1) / terr[:, None]
    return np.asarray(r), np.asarray(J)

def update(el, dp):
    el = el.copy()
    el[1:, FREE] += dp.reshape(NPL, len(FREE))
    return el

# Model transit index of each observation (epoch offsets from the default elements)
T_def, C_def = model_no_grad(el_default)
print(f"transits per planet: {C_def[1:]}", flush=True)
offset = {}
for p in range(1, NPL + 1):
    sel = planet == p
    nearest = np.array([np.argmin(np.abs(T_def[p, :C_def[p]] - t)) for t in tobs[sel]])
    offset[p] = int(np.round(np.median(nearest - epoch[sel])))
k = epoch + np.array([offset[p] for p in planet])
print("epoch offsets:", offset, flush=True)


# ----------------------------------------------------------------------------------------------
# 1. Levenberg-Marquardt best fit (cached: a resumed NS run must see the identical proposal)
# ----------------------------------------------------------------------------------------------
LM_FILE = OUT / "lm_fit.npz"

print("\n========== LM fit ==========")
if LM_FILE.exists():
    dd = np.load(LM_FILE)
    el_fit, cov, chi2 = dd["el_fit"], dd["cov"], float(dd["chi2"])
    print(f"loaded LM fit from {LM_FILE}: chi2 = {chi2:.2f}", flush=True)
else:
    el = el_default.copy()
    lam = 1e-3
    tic = time.perf_counter()
    r, J = residuals_and_jacobian(el)
    print(f"first gradient call (includes compilation): {time.perf_counter() - tic:.1f} s", flush=True)
    chi2 = r @ r
    print(f"iter 0: chi2 = {chi2:.6g}", flush=True)
    init_start = start = time.perf_counter()
    for it in range(1, LM_MAX_ITER):
        A, g = J.T @ J, J.T @ r
        while True:
            dp = np.linalg.solve(A + lam * np.diag(np.diag(A)), g)
            el_try = update(el, dp)
            r_try, J_try = residuals_and_jacobian(el_try)
            chi2_try = np.inf if r_try is None else r_try @ r_try
            if chi2_try < chi2 or lam > 1e8:
                break
            lam *= 10
        if chi2_try >= chi2:
            break
        converged = chi2 - chi2_try < 1e-4 * chi2
        el, r, J, chi2, lam = el_try, r_try, J_try, chi2_try, lam / 10
        print(f"iter {it}: chi2 = {chi2:.6g}".ljust(35) + f"{time.perf_counter() - start:.1f} s", flush=True)
        start = time.perf_counter()
        if converged:
            break
    print(f"LM fit {time.perf_counter() - init_start:.1f} s; chi2 = {chi2:.1f} for {len(r)} transits, "
          f"{J.shape[1]} parameters", flush=True)
    el_fit = el
    cov = np.linalg.inv(J.T @ J)                    # Fisher-matrix covariance at the best fit
    np.savez(LM_FILE, el_fit=el_fit, cov=cov, chi2=chi2, offsets=np.array([offset[p] for p in range(1, NPL + 1)]))

sigma = np.sqrt(np.diag(cov)).reshape(NPL, len(FREE))

# ----------------------------------------------------------------------------------------------
# 2. Likelihood for nested sampling (no-grad integrator: NS needs no derivatives)
#    Single-core timings (TRAPPIST-1, 25.5k steps): no_grad 0.215 s, reverse 0.239 s, all-Kepler pairs 0.49 s.
#    Fast kicks change transit times by < 0.003 sigma; h = 0.09 by < 0.03 sigma (h = 0.12 is NOT safe).
# ----------------------------------------------------------------------------------------------
print("\n Likelihood for nested sampling")
to_xvm = src.elements_to_xvm(t0, H)
if args.no_fast_kick:
    PP = tuple(tuple(False for _ in range(n_body)) for _ in range(n_body))
else:                                               # planet-planet pairs by fast kicks, star-planet by Kepler
    PP = tuple(tuple(i >= 1 and j >= 1 and i != j for j in range(n_body)) for i in range(n_body))
H_NS = args.h_ns or h
intr_ns = Integrator_no_grad.default(h=H_NS, t0=t0, tmax=tmax)
s_template = replace(State.from_ic(ElementsIC(t0, H, el_fit)), pair=PP)
print(f"NS likelihood: no-grad integrator, h = {H_NS}, fast kicks: {not args.no_fast_kick}", flush=True)

el_base = jnp.asarray(el_fit)                       # I and Omega (not sampled) come from here
planet_jax, k_jax = jnp.asarray(planet), jnp.asarray(k)
sample_keys = ["mass", "P", "t0", "ecos_omega", "esin_omega"]


def get_transit_times(par):
    """sampled parameters (each (7,)) -> model transit times at the observed epochs"""
    el = (el_base.at[1:, 0].set(par["mass"]).at[1:, 1].set(par["P"]).at[1:, 2].set(par["t0"])
                 .at[1:, 3].set(par["ecos_omega"]).at[1:, 4].set(par["esin_omega"]))
    x, v, m = to_xvm(el)
    _, tt = intr_ns(replace(s_template, x=x, v=v, m=m), tt_template)
    kk = jnp.minimum(k_jax, tt.count[planet_jax] - 1)    # safe index if a transit goes missing
    return tt.tt[planet_jax, kk]


def loglike_one(par):
    T = get_transit_times(par)
    ok = jnp.all(jnp.isfinite(T))
    logL = jnp.sum(tfpd.Normal(loc=jnp.where(ok, T, tobs), scale=terr).log_prob(tobs))
    return jnp.where(ok, logL, -jnp.inf)


loglike_jit = jax.jit(loglike_one)
LOGL_MAX = -0.5 * chi2 - 0.5 * len(terr) * np.log(2 * np.pi) - np.sum(np.log(terr))   # log L at the LM fit
print(f'Calculated LogL_max: {LOGL_MAX}')

class NSProgress:
    """Throttled progress line (a plain log line every `every` s in a batch job)."""
    def __init__(self, logL_max=LOGL_MAX, every=60.0):
        self.logL_max, self.every = logL_max, every
        self.calls, self.skipped, self.best, self.gap0 = 0, 0, -np.inf, None
        self.t_start = self.t_last = time.perf_counter()
        self.lock = threading.Lock()
        self.proc = psutil.Process(); self.proc.cpu_percent(None)
        self.bar = tqdm(total=100, desc="best log L → max", mininterval=every, file=sys.stdout,
                        bar_format="{desc}: {percentage:3.0f}%|{bar}| [{elapsed}]{postfix}")

    def update(self, logL, n_skipped=0):
        with self.lock:
            self.calls += logL.size
            self.skipped += n_skipped
            fin = logL[np.isfinite(logL)]
            if fin.size:
                self.best = max(self.best, float(fin.max()))
            now = time.perf_counter()
            if now - self.t_last < self.every or not np.isfinite(self.best):
                return
            self.t_last = now
            gap = max(self.logL_max - self.best, 1.0)
            if self.gap0 is None:
                self.gap0 = max(gap, 10.0)
            self.bar.n = 100 * np.log10(self.gap0 / gap) / np.log10(self.gap0)
            cores = self.proc.cpu_percent(None) / 100
            self.bar.set_postfix_str(f"calls {self.calls:,} ({self.calls / (now - self.t_start):,.1f}/s), "
                                     f"{self.skipped:,} outside box | best log L {self.best:.1f} "
                                     f"(LM {self.logL_max:.1f}) | {cores:.1f} cores busy", refresh=False)
            self.bar.refresh()

    def close(self):
        self.bar.close()

PROG = None

# jaxns vmaps its slice sampler, so lanes whose while_loop already finished are still sent to the
# callback, with an unchanged (frozen) point. In the Kepler-51 run this was ~45% of all calls
# (15.6 M computed vs 8.7 M counted by jaxns). Remember recent results and skip exact repeats.
_CACHE, _CACHE_MAX = {}, 200_000
CACHE_STATS = {"hits": 0, "computed": 0}


def _host_batch(par):
    """Evaluate a batch on N_WORKERS threads; skip points outside the prior box and exact repeats."""
    par = {kk: np.asarray(v) for kk, v in par.items()}
    inside = par.pop("inside") > 0.5
    n = inside.shape[0]
    flat = np.ascontiguousarray(np.concatenate([par[kk].reshape(n, -1) for kk in sample_keys], axis=1))
    out = np.full(n, -np.inf)
    todo, keys = [], {}
    for i in np.flatnonzero(inside):
        key = flat[i].tobytes()
        if key in _CACHE:
            out[i] = _CACHE[key]
        elif key in keys:                               # duplicate inside this batch
            keys[key].append(i)
        else:
            keys[key] = [i]
            todo.append(i)
    if todo:
        pts = [{kk: v[i] for kk, v in par.items()} for i in todo]
        vals = [float(r) for r in map_parallel(loglike_jit, pts, max_workers=N_WORKERS)]
        if len(_CACHE) > _CACHE_MAX:
            _CACHE.clear()
        for i, val in zip(todo, vals):
            key = flat[i].tobytes()
            _CACHE[key] = val
            out[keys[key]] = val
    CACHE_STATS["computed"] += len(todo)
    CACHE_STATS["hits"] += int(inside.sum()) - len(todo)
    if PROG is not None:
        PROG.update(out[todo], n_skipped=int((~inside).sum()))
    return out


@custom_vmap
def loglike(par):
    return loglike_one(par)

@loglike.def_vmap
def _(axis_size, in_batched, par):
    """jaxns vmaps the model: send the whole batch to the host thread pool in one callback."""
    par = jax.tree.map(lambda a, b: a if b else jnp.broadcast_to(a, (axis_size,) + a.shape),
                       par, in_batched[0])
    return jax.pure_callback(_host_batch, jax.ShapeDtypeStruct((axis_size,), jnp.float64), par), True


# ----------------------------------------------------------------------------------------------
# Prior: uniform box (uniform in e and ω), sampled through a Gaussian around the LM fit
# ----------------------------------------------------------------------------------------------
def get_parameter_bounds(n_planet, t0_guess, p_guess, dtic=0.2, dp_frac=1e-2, emax=0.2,
                         mmin=1e-7, mmax=1e-3):
    t0_guess, p_guess = np.asarray(t0_guess), np.asarray(p_guess)
    assert len(t0_guess) == n_planet and len(p_guess) == n_planet
    ones = np.ones(n_planet)
    return {"t0": [t0_guess - dtic, t0_guess + dtic],
        "P": [p_guess * (1 - dp_frac), p_guess * (1 + dp_frac)],
        "ecos_omega": [-emax * ones, emax * ones],
        "esin_omega": [-emax * ones, emax * ones],
        "mass": [mmin * ones, mmax * ones],}


param_bounds = get_parameter_bounds(NPL, t0_guess=el_fit[1:, 2], p_guess=el_fit[1:, 1],
                                    dtic=0.05, dp_frac=2e-4, mmax=1e-4)

INFL = args.infl
if args.cov_file:                                   # proposal from a pilot posterior (recommended for small INFL)
    pf = np.load(args.cov_file)
    if "samples" in pf:
        smp = np.asarray(pf["samples"]).reshape(len(pf["samples"]), NFREE)
        mu_np, cov_q = smp.mean(0), np.cov(smp, rowvar=False)
    else:
        mu_np, cov_q = np.asarray(pf["mean"]).ravel(), np.asarray(pf["cov"])
    print(f"proposal from {args.cov_file}: sigma_pilot / sigma_Fisher range "
          f"{np.min(np.sqrt(np.diag(cov_q) / np.diag(cov))):.2f} .. "
          f"{np.max(np.sqrt(np.diag(cov_q) / np.diag(cov))):.2f}", flush=True)
else:
    mu_np, cov_q = el_fit[1:, FREE].ravel(), cov
mu_q = jnp.asarray(mu_np)
L_q = jnp.asarray(np.linalg.cholesky(cov_q)) * INFL
lo_box = np.stack([param_bounds[kk][0] for kk in sample_keys], 1).ravel()
hi_box = np.stack([param_bounds[kk][1] for kk in sample_keys], 1).ravel()
log_pi_box = -np.sum(np.log(hi_box - lo_box))
log_det_L = jnp.sum(jnp.log(jnp.diag(L_q)))

fisher_in_box = np.all((np.asarray(mu_q) - 5 * INFL * np.sqrt(np.diag(cov_q)) > lo_box) &
                       (np.asarray(mu_q) + 5 * INFL * np.sqrt(np.diag(cov_q)) < hi_box))
print(f"proposal: INFL = {INFL}, 5*INFL*sigma inside prior box for all params: {fisher_in_box}", flush=True)


def prior_model():
    z = Prior(tfpd.Normal(jnp.zeros(NFREE), jnp.ones(NFREE)), name="z").realise()
    x = mu_q + L_q @ z
    el = x.reshape(NPL, len(FREE))
    inside = jnp.all((x >= lo_box) & (x <= hi_box))
    par = {kk: el[:, j] for j, kk in enumerate(sample_keys)}
    par["inside"] = inside.astype(jnp.float64)       # lets the host skip integrating rejected points
    ecc = jnp.hypot(par["ecos_omega"], par["esin_omega"])
    log_q = jnp.sum(tfpd.Normal(0., 1.).log_prob(z)) - log_det_L
    ll = loglike(par) - jnp.sum(jnp.log(ecc + 1e-7)) + log_pi_box - log_q
    return jnp.where(inside, ll, -jnp.inf)


# -------------------------------------
# Benchmark
# -------------------------------------
print("\n compiling the NS likelihood...", flush=True)
tic = time.perf_counter()
par_fit = {kk: jnp.asarray(el_fit[1:, FREE[j]]) for j, kk in enumerate(sample_keys)}
logL_fit = float(loglike_jit(par_fit))
print(f"compile + first call: {time.perf_counter() - tic:.1f} s", flush=True)
print(f"log L at LM fit: NS integrator {logL_fit:.3f} vs LM {LOGL_MAX:.3f} "
      f"(difference {logL_fit - LOGL_MAX:+.3f}; should be << 1)", flush=True)
if H_NS == h and not abs(logL_fit - LOGL_MAX) < 1.0:   # with a different --h-ns only a warning
    sys.exit("ERROR: the jitted NS likelihood disagrees with the LM fit at the same parameters; "
             "not starting nested sampling (check src/ics/init_nbody.py and the XLA runtime).")

rng = np.random.default_rng(42)
n_bench = args.n_bench or 4 * N_WORKERS
zb = rng.standard_normal((n_bench, NFREE))
xb = (np.asarray(mu_q) + zb @ np.asarray(L_q).T).reshape(n_bench, NPL, len(FREE))
bench = {kk: xb[:, :, j] for j, kk in enumerate(sample_keys)}
bench["inside"] = np.ones(n_bench)
tic = time.perf_counter()
res = _host_batch(bench)
elapsed = time.perf_counter() - tic
eval_per_sec = n_bench / elapsed
print("\n========== Likelihood benchmark ==========")
print(f"{n_bench} calls on {N_WORKERS} threads: {elapsed:.1f} s -> {eval_per_sec:.2f} calls/s "
      f"({elapsed * N_WORKERS / n_bench:.2f} core-s per call); finite: {np.isfinite(res).sum()}/{n_bench}")
D = NFREE
nlive = args.nlive or 30 * D
nslices = args.num_slices or 5 * D
# Calibrated on the Kepler-51 run (D=15, nlive=450, 75 slices, INFL=7): H = 25.8 nats ~ D (ln INFL - 0.2),
# samples = nlive (H + 17.5), ~5.9 likelihood calls per slice step (repeats of frozen lanes not included).
H_guess = max(D * (np.log(INFL) - 0.2), 5.0)
n_samples_guess = nlive * (H_guess + 17.5)
n_calls_guess = n_samples_guess * nslices * 5.9
print(f"estimated NS cost: nlive {nlive}, {nslices} slices/replacement, H ~ {H_guess:.0f} nats, "
      f"~{n_samples_guess:.2g} samples -> ~{n_calls_guess:.2g} calls ~ "
      f"{n_calls_guess / eval_per_sec / 3600:.1f} h on this node", flush=True)
for n_eval in [1e6, 1e7, 1e8]:
    print(f"{n_eval:>10,.0f} calls: {n_eval / eval_per_sec / 3600:8.1f} h")
if args.bench_only:
    sys.exit(0)

# ----------------------------------------------------------------------------------------------
# 3. Nested sampling 
# ----------------------------------------------------------------------------------------------
model = Model(prior_model=prior_model)
model.sanity_check(key=jax.random.PRNGKey(1), num_samples=N_WORKERS)

ns_kwargs = dict(model=model, verbose=True, collect_phantom_samples=not args.no_phantom,
                 root_allocation_degree=args.nlive, replacement_width=args.width)
if args.num_slices is not None:
    ns_kwargs["sampler"] = UniDimSliceSampler(num_slices=args.num_slices)
sampler = NestedSampler(**ns_kwargs)

print(f"Starting nested sampling (checkpoints in {CKPT}, every {args.ckpt_cadence:.0f} s)", flush=True)
PROG = NSProgress()
start = time.perf_counter()
try:
    state = sampler.run(key=jax.random.PRNGKey(args.seed), checkpoint_dir=CKPT,
                        checkpoint_cadence=args.ckpt_cadence)
finally:
    PROG.close()
print(f"Nested sampling finished in {(time.perf_counter() - start) / 3600:.2f} h this job, "
      f"{PROG.calls:,} likelihood calls; {CACHE_STATS['hits']:,} repeated points served from cache", flush=True)

# ----------------------------------------------------------------------------------------------
# 4. Save results and plot/save the plot
# ----------------------------------------------------------------------------------------------
results = state.to_result().trim()
results.save(str(OUT / "results.pkl"))
with open(OUT / "summary.txt", "w") as f:
    results.summary(f)
results.summary()

z = np.asarray(results.resample(5000, key=jax.random.PRNGKey(7)).X_samples["z"])
X = (np.asarray(mu_q) + z @ np.asarray(L_q).T).reshape(-1, NPL, len(FREE))
post = {kk: X[:, :, j] for j, kk in enumerate(sample_keys)}
np.savez(OUT / "posterior.npz", **post, z=z, mu_q=np.asarray(mu_q), L_q=np.asarray(L_q),
         el_fit=el_fit, cov=cov, cov_q=cov_q, infl=INFL,
         log_Z=float(results.log_Z_mean), log_Z_err=float(results.log_Z_uncert),
         H=float(results.H_mean), ess=float(results.ess),
         system=args.system, toff=TOFF if args.system == "trappist-1" else 0.0)
print("log Z:", float(results.log_Z_mean), "+-", float(results.log_Z_uncert), flush=True)

# TTVFast-style table: per planet (m, P, sqrt(e) cos w, sqrt(e) sin w, t0)
ns_h, ns_k = post["ecos_omega"], post["esin_omega"]
ns_e = np.hypot(ns_h, ns_k)
ns_w = np.arctan2(ns_k, ns_h) + np.pi                # + pi: TTVFast convention
ns_ec, ns_es = np.sqrt(ns_e) * np.cos(ns_w), np.sqrt(ns_e) * np.sin(ns_w)
nestsmp = np.column_stack([arr[:, i] for i in range(NPL) for arr in (post["mass"], post["P"], ns_ec, ns_es, post["t0"])])
np.save(OUT / "nestsmp.npy", nestsmp)
print("results saved to", OUT, flush=True)

try:
    results.plot_diagnostics(save_file=str(OUT / "diagnostics.png"))
    results.plot_evidence(num_samples=1000, conditionings=("classic", "phantom") if not args.no_phantom
                          else ("classic",), key=jax.random.PRNGKey(3), save_name=str(OUT / "evidence.png"))
except Exception as e:                                
    print("plotting failed:", repr(e), flush=True)
