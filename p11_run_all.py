import numpy as np, json, time
from scipy import stats
from p11_sim import *
OUT = {}; t0 = time.time()
def log(*a): print(*a, f"[{time.time()-t0:.0f}s]", flush=True)
# ---------------- Table 5: base generator
T5 = {}
for T in (1, 3):
    for rs in (0.3, 0.6, 0.8):
        H, R = evaluate(dict(BASECFG, T=T, rs=rs), reps=200)
        T5[f"T{T}_rs{rs}"] = {k: dict(hit=ci(v), p5p95=list(pint(v)), rho=ci(R[k])) for k, v in H.items()}
        T5[f"T{T}_rs{rs}"]["d_exp"] = ci(H["RSRPI-EB"] - H["EB, exposure-only SPF"])
        T5[f"T{T}_rs{rs}"]["d_full"] = ci(H["RSRPI-EB"] - H["EB, full-covariate SPF"])
        T5[f"T{T}_rs{rs}"]["d_svi"] = ci(H["RSRPI-EB"] - H["S+V+I only"])
        log("T5", T, rs, {k: round(v.mean(), 3) for k, v in H.items()})
OUT["table5"] = T5
# ---------------- Robustness to the generator (r_s = 0.6)
ROB = {}
for gname, extra in [("G0 base", {}), ("G0 base", dict(sev_shift=True)), ("G1 no interaction", {}),
                     ("G2 weak covariates", {}), ("G3 latent factor", {})]:
    key = gname + (" + C1" if extra else "")
    for T in (1, 3):
        H, R = evaluate(dict(BASECFG, T=T, rs=0.6, gen=gname, **extra), reps=200)
        ROB[f"{key}|T{T}"] = dict(hits={k: v.mean() for k, v in H.items()},
                                  d_exp=ci(H["RSRPI-EB"] - H["EB, exposure-only SPF"]),
                                  d_full=ci(H["RSRPI-EB"] - H["EB, full-covariate SPF"]))
        log("ROB", key, T, {k: round(v.mean(), 3) for k, v in H.items()})
OUT["robust"] = ROB
json.dump(OUT, open("p11_results_a.json", "w"), indent=1, default=float)
