"""Paper 11: Monte Carlo evaluation of the Road Safety Risk Priority Index (RSRPI).
Fully specified data-generating process, screening methods and metrics (Algorithm 1)."""
import numpy as np
from scipy import stats

N_SITES, TOP = 200, 20
GEN = {  # coefficients of log mu on standardised speed, exposure, deficiency, S x V interaction, latent factor
    "G0 base":        dict(bS=0.35, bV=0.30, bI=0.25, bSV=0.20, bL=0.0, su=0.40),
    "G1 no interaction": dict(bS=0.35, bV=0.30, bI=0.25, bSV=0.00, bL=0.0, su=0.40),
    "G2 weak covariates": dict(bS=0.18, bV=0.15, bI=0.12, bSV=0.10, bL=0.0, su=0.55),
    "G3 latent factor":   dict(bS=0.12, bV=0.10, bI=0.08, bSV=0.00, bL=0.45, su=0.25),
}
BASECFG = dict(T=3, rs=0.6, noise=1.0, ttc_thr=1.5, epdo=(10, 3, 1), miss=0.0, gen="G0 base")

def zs(x): return (x - x.mean())/x.std()

def network(rng, cfg, n=N_SITES):
    g = GEN[cfg["gen"]]; nm = cfg["noise"]
    E = 8000*np.exp(rng.normal(0, 0.5, n))                 # entering vehicles per 12 h
    ped = 120*np.exp(rng.normal(0, 0.8, n))                # ped/h
    Lx = rng.uniform(8, 25, n)                              # crossing length, m
    v85 = rng.normal(52, 7, n); I = rng.uniform(20, 90, n)
    zS, zI = zs(v85), zs(I); zV = zs(np.log(ped) + 0.5*zs(Lx)*0.8)
    zL = rng.normal(0, 1, n); u = rng.normal(0, g["su"], n)
    mu = 0.30*(E/8000)**0.6*np.exp(g["bS"]*zS + g["bV"]*zV + g["bI"]*zI + g["bSV"]*zS*zV + g["bL"]*zL + u - 0.25)
    # conflict propensity correlated with latent log-risk (surrogate validity r_s)
    zc = cfg["rs"]*zs(np.log(mu)) + np.sqrt(1 - cfg["rs"]**2)*rng.normal(0, 1, n)
    Nc = rng.poisson(E/1000*3.0*np.exp(0.5*zc - 0.125))     # conflicts in a 12-h video observation
    m_ttc = 2.2*np.exp(-0.25*zc); m_pet = 3.0*np.exp(-0.25*zc)
    Ns = rng.binomial(Nc, stats.norm.cdf((np.log(cfg["ttc_thr"]) - np.log(m_ttc))/0.45))
    ttc5 = m_ttc*np.exp(-1.645*0.45) + rng.normal(0, 0.10*nm, n)
    pet15 = m_pet*np.exp(-1.036*0.50) + rng.normal(0, 0.15*nm, n)
    v85o = v85 + rng.normal(0, 2.0*nm, n)
    sd_v = 8.0; spd = stats.norm.cdf((v85o - 1.04*sd_v - 50)/sd_v) + rng.normal(0, 0.03*nm, n)
    pedo = ped*np.exp(rng.normal(0, 0.25*nm, n)); Io = np.clip(I + rng.normal(0, 8*nm, n), 0, 100)
    T = cfg["T"]; K = rng.poisson(mu*T)
    pF = np.clip(0.08*np.exp(0.06*(v85 - 52)), 0, 0.5); F = rng.binomial(K, pF); S = K - F
    shift = -0.35*zS if cfg.get("sev_shift", False) else 0.0          # C1: slight-injury crashes shifted away from fast sites
    Lc = rng.poisson(3*mu*T*np.exp(shift + rng.normal(0, 0.5, n) - 0.125))
    return dict(mu=mu, E=E, Nc=Nc, Ns=Ns, ttc5=ttc5, pet15=pet15, v85=v85o, spd=spd, ped=pedo, Lx=Lx, I=Io,
                F=F, S=S, L=Lc, v85true=v85, pedtrue=ped)

def glm_poisson(X, y, off, iters=50):
    b = np.zeros(X.shape[1]); b[0] = np.log(max(y.mean(), 1e-3)) - off.mean()
    for _ in range(iters):
        eta = X@b + off; m = np.exp(eta); W = m; z = eta - off + (y - m)/m
        b_new = np.linalg.solve(X.T@(W[:, None]*X) + 1e-8*np.eye(X.shape[1]), X.T@(W*z))
        if np.max(np.abs(b_new - b)) < 1e-8: b = b_new; break
        b = b_new
    return np.exp(X@b + off)

def empirical_bayes(d, T, covariates):
    """EB estimate of all injury crashes (Hauer et al. [7]); SPF ln E[N] = b0 + b1 ln E (+ covariates); NB dispersion by moments."""
    y = (d["F"] + d["S"] + d["L"]).astype(float)
    cols = [np.ones_like(y), np.log(d["E"]/8000)]
    if covariates: cols += [zs(d["v85"]), zs(np.log(d["ped"])), zs(d["Lx"]), zs(d["I"]), zs(d["v85"])*zs(np.log(d["ped"]))]
    X = np.column_stack(cols); mhat = glm_poisson(X, y, np.full_like(y, np.log(T)))
    k = max(1e-6, ((y - mhat)**2 - y).sum()/(mhat**2).sum())
    w = 1/(1 + k*mhat); return w*mhat + (1 - w)*y

def mm(x, lo=None, hi=None, reverse=False):
    lo = np.min(x) if lo is None else lo; hi = np.max(x) if hi is None else hi
    s = np.clip((x - lo)/(hi - lo if hi > lo else 1.0), 0, 1)
    return 1 - s if reverse else s

def dimensions(d, cfg, bounds=None, miss_mask=None):
    """Direction-aware normalisation, Eqs. (5)-(7). bounds: dict of fixed (P5, P95) reference bounds."""
    def N(key, x, rev=False):
        if bounds is None: return mm(x, reverse=rev)
        lo, hi = bounds[key]; return mm(x, lo, hi, reverse=rev)
    CR = d["Nc"]/d["E"]*1000
    SCR = np.where(d["Nc"] > 0, d["Ns"]/np.maximum(d["Nc"], 1), 0.0)    # Eq. (4) with N_c = 0 -> 0
    C = np.mean([N("CR", CR), N("SCR", SCR), N("TTC", d["ttc5"], True), N("PET", d["pet15"], True)], axis=0)
    if miss_mask is not None:   # sites without conflict observations: impute the median C of observed sites
        C = C.copy(); C[miss_mask] = np.median(C[~miss_mask])
    S = np.mean([N("v85", d["v85"]), N("spd", d["spd"])], axis=0)
    V = np.mean([N("ped", np.log(d["ped"])), N("Lx", d["Lx"])], axis=0)
    I = N("I", d["I"])
    a, b, c = cfg["epdo"]; epdo = a*d["F"] + b*d["S"] + c*d["L"]
    eb = empirical_bayes(d, cfg["T"], False)
    return dict(C=C, S=S, V=V, I=I, H_epdo=N("epdo", epdo) if bounds is None else mm(epdo), H_eb=mm(eb), epdo=epdo, eb=eb)

def scores(d, cfg, w=None, bounds=None, miss_mask=None):
    D = dimensions(d, cfg, bounds, miss_mask); w = np.ones(5)/5 if w is None else w
    out = {"Crash-only (EPDO)": D["epdo"], "EB, exposure-only SPF": D["eb"],
           "EB, full-covariate SPF": empirical_bayes(d, cfg["T"], True),
           "Conflict-only (C*)": D["C"], "S+V+I only": (D["S"] + D["V"] + D["I"])/3,
           "RSRPI, H from EPDO": w@np.vstack([D["C"], D["S"], D["V"], D["I"], D["H_epdo"]]),
           "RSRPI-EB": w@np.vstack([D["C"], D["S"], D["V"], D["I"], D["H_eb"]])}
    return out, D

def hit(score, mu, k=TOP):
    sel = np.argsort(-score, kind="stable")[:k]; true = np.argsort(-mu)[:k]
    return len(np.intersect1d(sel, true))/k

def evaluate(cfg, reps=200, seed=2026):
    rng = np.random.default_rng(seed); H = {}; R = {}
    for _ in range(reps):
        d = network(rng, cfg); sc, _ = scores(d, cfg)
        for k, s in sc.items():
            H.setdefault(k, []).append(hit(s, d["mu"])); R.setdefault(k, []).append(stats.spearmanr(s, d["mu"])[0])
    return {k: np.array(v) for k, v in H.items()}, {k: np.array(v) for k, v in R.items()}

def ci(x): return x.mean(), 1.96*x.std(ddof=1)/np.sqrt(len(x))
def pint(x): return np.percentile(x, [5, 95])
