import numpy as np, json, time
from scipy import stats
from p11_sim import *
t0 = time.time(); REPS = 200; cfg0 = dict(BASECFG)   # T = 3, r_s = 0.6, G0
def log(*a): print(*a, f"[{time.time()-t0:.0f}s]", flush=True)
def run(cfg, fn, reps=REPS, seed=2026):
    rng = np.random.default_rng(seed); out = []
    for _ in range(reps): out.append(fn(rng, cfg))
    return np.array(out)
def base_hit(rng, cfg, **kw):
    d = network(rng, cfg); sc, _ = scores(d, cfg, **kw); return hit(sc["RSRPI-EB"], d["mu"])
R = {}
h = run(cfg0, base_hit); R["base"] = (h.mean(), *ci(h)[1:], *pint(h)); log("base", R["base"])
h = run(dict(cfg0, noise=2.0), base_hit); R["noise_x2"] = (h.mean(), ci(h)[1], *pint(h)); log("noise", R["noise_x2"])
def miss_hit(rng, cfg):
    d = network(rng, cfg); m = rng.random(N_SITES) < 0.2; sc, _ = scores(d, cfg, miss_mask=m); return hit(sc["RSRPI-EB"], d["mu"])
h = run(cfg0, miss_hit); R["missing20"] = (h.mean(), ci(h)[1], *pint(h)); log("missing", R["missing20"])
for thr in (1.0, 2.0):
    h = run(dict(cfg0, ttc_thr=thr), base_hit); R[f"ttc{thr}"] = (h.mean(), ci(h)[1], *pint(h)); log("ttc", thr, R[f"ttc{thr}"])
def epdo_hit(rng, cfg):
    d = network(rng, cfg); sc, _ = scores(d, cfg); return hit(sc["RSRPI, H from EPDO"], d["mu"]), hit(sc["Crash-only (EPDO)"], d["mu"])
for wts in ((10, 3, 1), (5, 2, 1), (20, 5, 1)):
    h = run(dict(cfg0, epdo=wts), epdo_hit); R[f"epdo{wts}"] = (h[:, 0].mean(), ci(h[:, 0])[1], h[:, 1].mean()); log("epdo", wts, R[f"epdo{wts}"])
# random weights: 50 Dirichlet vectors per replication (10,000 evaluations)
def wt_hits(rng, cfg):
    d = network(rng, cfg); _, D = scores(d, cfg); W = rng.dirichlet(np.ones(5), 50)
    M = np.vstack([D["C"], D["S"], D["V"], D["I"], D["H_eb"]])
    return [hit(w@M, d["mu"]) for w in W]
h = run(cfg0, wt_hits).ravel(); R["weights"] = (h.mean(), *np.percentile(h, [5, 95])); log("weights", R["weights"])
# classes, override, threshold
def classes(rng, cfg):
    d = network(rng, cfg); sc, D = scores(d, cfg); C, S, V, H = D["C"], D["S"], D["V"], D["H_eb"]
    true = np.zeros(N_SITES, bool); true[np.argsort(-d["mu"])[:TOP]] = True
    top_idx = np.zeros(N_SITES, bool); top_idx[np.argsort(-sc["RSRPI-EB"])[:TOP]] = True
    crit = (d["v85true"] >= np.percentile(d["v85true"], 67)) & (d["pedtrue"] >= np.percentile(d["pedtrue"], 67))
    res = []
    for tau in (0.4, 0.5, 0.6):
        A = (C >= tau) & (H >= tau); B = ~A & (S >= tau) & (V >= tau)
        AB = A | B
        missed = crit & ~top_idx
        res += [AB.mean(), (AB & true).sum()/TOP, missed.sum()/max(crit.sum(), 1), (B & missed).sum()/max(missed.sum(), 1)]
    return res
h = run(cfg0, classes); R["classes"] = h.mean(0).tolist(); log("classes", np.round(h.mean(0), 3))
# population change: +20 new sites and one outlier; min-max vs fixed reference bounds
REFKEYS = ["CR", "SCR", "TTC", "PET", "v85", "spd", "ped", "Lx", "I", "epdo"]
def ref_bounds(rng, cfg):
    d = network(rng, cfg); CR = d["Nc"]/d["E"]*1000; SCR = np.where(d["Nc"] > 0, d["Ns"]/np.maximum(d["Nc"], 1), 0)
    v = dict(CR=CR, SCR=SCR, TTC=d["ttc5"], PET=d["pet15"], v85=d["v85"], spd=d["spd"], ped=np.log(d["ped"]), Lx=d["Lx"], I=d["I"], epdo=d["F"]*10+d["S"]*3+d["L"])
    return {k: tuple(np.percentile(v[k], [5, 95])) for k in REFKEYS}
def concat(a, b): return {k: np.concatenate([a[k], b[k]]) for k in a}
def popchange(rng, cfg):
    bnd = ref_bounds(rng, cfg); d = network(rng, cfg); new = network(rng, cfg, n=20)
    out = []
    for bounds in (None, bnd):
        s0 = scores(d, cfg, bounds=bounds)[0]["RSRPI-EB"]; top0 = set(np.argsort(-s0)[:TOP])
        dd = concat(d, new); s1 = scores(dd, cfg, bounds=bounds)[0]["RSRPI-EB"]
        top1_orig = set(np.argsort(-s1[:N_SITES])[:TOP])                 # ranking among the original 200 sites
        comb = np.argsort(-s1)[:22]; entered = (comb >= N_SITES).sum()/22    # new sites in the top 10% of 220
        do = {k: v.copy() for k, v in d.items()}; j = int(np.argmin(d["mu"]))
        do["ped"][j] *= 10; do["v85"][j] += 25; do["Nc"][j] *= 5         # one extreme outlier site
        s2 = scores(do, cfg, bounds=bounds)[0]["RSRPI-EB"]
        top2 = set(np.argsort(-np.delete(s2, j))[:TOP]); top0x = set(np.argsort(-np.delete(s0, j))[:TOP])
        out += [1 - len(top0 & top1_orig)/TOP, entered, 1 - len(top0x & top2)/TOP]
    return out
h = run(cfg0, popchange); R["popchange"] = h.mean(0).tolist(); log("pop", np.round(h.mean(0), 3))
json.dump(R, open("p11_results_t6.json", "w"), indent=1, default=float)
