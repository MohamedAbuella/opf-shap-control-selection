"""SHAP-based selection of the most effective OPF control variables (IEEE 30-bus, pandapower).
Run:  pip install pandapower numpy scipy scikit-learn shap  &&  python opf_study.py
Pipeline per load level: Sobol-sample the 24 controls -> AC power flow -> gradient-boosting surrogate
-> SHAP importance -> solve the OPF (SLSQP) with only the top-k controls vs sensitivity, cost-augmented
sensitivity, random-k and all controls.  Experiment 1: free selection among all 24 controls.
Experiment 2: the 5 generator powers are always free for every method; methods compete on voltage/reactive controls only.
Writes results.json and dashboard.html (data embedded; just open the HTML)."""
import json, time, pathlib
import numpy as np, pandapower as pp, pandapower.networks as pn, shap, warnings
from scipy.optimize import minimize
from scipy.stats import qmc, spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
warnings.filterwarnings("ignore")

SCALES = [1.0, 1.2, 1.4]      # load multipliers (1.0 = 283.4 MW)
NS, MAXIT = 5000, 40            # SHAP training samples / SLSQP iterations
KS = [4, 8, 12]               # experiment 1: number of top-ranked controls tested
KS2 = [2, 4, 8]               # experiment 2: voltage/reactive controls added to the 5 generator powers
SHUNT_BUSES = [10, 12, 15, 17, 20, 21, 23, 24, 29]   # 1-based, as in the paper
TAP_TRAFOS = [0, 1, 4, 6]     # 6-9, 6-10, 4-12, 28-27
RAT = {(1,2):130,(1,3):130,(2,4):65,(3,4):130,(2,5):130,(2,6):65,(4,6):90,(5,7):70,(6,7):130,(6,8):32,
 (12,14):32,(12,15):32,(12,16):32,(14,15):16,(16,17):16,(15,18):16,(18,19):16,(19,20):32,(10,20):32,
 (10,17):32,(10,21):32,(10,22):32,(21,22):32,(15,23):16,(22,24):16,(23,24):16,(24,25):16,(25,26):16,
 (25,27):16,(27,29):16,(27,30):16,(29,30):16,(8,28):32,(6,28):32}   # Table VIII of the paper (MVA)

# Table VI/VII of the paper: bus -> (a, b, Pmin, Pmax, Qmin, Qmax, start P, start V)
PAPER = {1: (.00375, 2, 50, 200, -20, 250, 0, 1.05), 2: (.0175, 1.75, 20, 80, -20, 100, 80, 1.04),
         5: (.0625, 1, 15, 50, -15, 80, 50, 1.01), 8: (.00834, 3.25, 10, 35, -15, 60, 20, 1.01),
         11: (.025, 3, 10, 30, -10, 50, 20, 1.05), 13: (.025, 3, 12, 40, -15, 60, 20, 1.05)}

def paper_data(net):
    """Replace pandapower's cost/limits with the paper's generator data."""
    for i, r in net.poly_cost.iterrows():
        b = 1 if r.et == "ext_grid" else int(net.gen.bus[r.element]) + 1
        a, c1 = PAPER[b][:2]; net.poly_cost.loc[i, ["cp2_eur_per_mw2", "cp1_eur_per_mw", "cp0_eur"]] = [a, c1, 0.0]
    for g in net.gen.index:
        _, _, pl, ph, ql, qh, p0, v0 = PAPER[int(net.gen.bus[g]) + 1]
        net.gen.loc[g, ["min_p_mw", "max_p_mw", "min_q_mvar", "max_q_mvar", "p_mw", "vm_pu"]] = [pl, ph, ql, qh, p0, v0]
    _, _, pl, ph, ql, qh, _, v0 = PAPER[1]
    net.ext_grid.loc[0, ["min_p_mw", "max_p_mw", "min_q_mvar", "max_q_mvar", "vm_pu"]] = [pl, ph, ql, qh, v0]

def build(scale):
    net = pn.case_ieee30(); paper_data(net)
    net.load[["p_mw", "q_mvar"]] *= scale
    for t in TAP_TRAFOS:
        net.trafo.loc[t, ["tap_side", "tap_neutral", "tap_min", "tap_max", "tap_step_percent"]] = ["hv", 0, -8, 8, 1.25]
    sh = [pp.create_shunt(net, b - 1, q_mvar=0.0, p_mw=0.0) for b in SHUNT_BUSES]
    C = []  # (name, kind, index, lo, hi, x0)
    for g in net.gen.index:
        C.append((f"Pg{net.gen.bus[g]+1}", "P", g, net.gen.min_p_mw[g], net.gen.max_p_mw[g], net.gen.p_mw[g]))
    C.append(("Vg1", "Vs", 0, .95, 1.1, 1.0))
    for g in net.gen.index: C.append((f"Vg{net.gen.bus[g]+1}", "V", g, .95, 1.1, 1.0))
    for t in TAP_TRAFOS: C.append((f"T{net.trafo.hv_bus[t]+1}-{net.trafo.lv_bus[t]+1}", "T", t, -8, 8, 0))
    for s, b in zip(sh, SHUNT_BUSES): C.append((f"Qsh{b}", "Q", s, 0, 5, 0))
    net._C = C
    net.trafo["tap_pos"] = net.trafo.tap_pos.astype(float)
    net._pc = [(r.et, int(r.element), r.cp2_eur_per_mw2, r.cp1_eur_per_mw, r.cp0_eur) for r in net.poly_cost.itertuples()]
    fr = net.line.from_bus.values + 1; to = net.line.to_bus.values + 1
    net._rat = np.array([RAT.get((a, b), RAT.get((b, a), np.inf)) for a, b in zip(fr, to)], float)
    net._lb = np.array([b for b in net.bus.index if b not in set(net.gen.bus) | set(net.ext_grid.bus)])
    return net

def apply(net, x):
    for (nm, k, i, lo, hi, _), v in zip(net._C, x):
        if k == "P": net.gen.at[i, "p_mw"] = v
        elif k == "V": net.gen.at[i, "vm_pu"] = v
        elif k == "Vs": net.ext_grid.at[i, "vm_pu"] = v
        elif k == "T": net.trafo.at[i, "tap_pos"] = float(v)
        else: net.shunt.at[i, "q_mvar"] = -v   # capacitive injection

def evaluate(net, x):
    apply(net, x)
    try: pp.runpp(net, numba=False)
    except Exception: return 1e9, dict(cost=1e9, vio=99, vm=None)
    vm = net.res_bus.vm_pu.values; lb = net._lb
    dv = np.maximum(0, .95 - vm[lb]) + np.maximum(0, vm[lb] - 1.1)
    rl = net.res_line
    S = np.sqrt(np.maximum(rl.p_from_mw**2 + rl.q_from_mvar**2, rl.p_to_mw**2 + rl.q_to_mvar**2)).values
    ov = np.maximum(0, S / net._rat - 1)
    q = net.res_gen.q_mvar.values
    dq = np.maximum(0, net.gen.min_q_mvar.values - q) + np.maximum(0, q - net.gen.max_q_mvar.values)
    ps = net.res_ext_grid.p_mw.values[0]; dp = max(0, ps - net.ext_grid.max_p_mw[0], net.ext_grid.min_p_mw[0] - ps)
    pg, ps0 = net.res_gen.p_mw.values, net.res_ext_grid.p_mw.values[0]
    cost = sum(a*p*p + b*p + c for p, a, b, c in ((pg[e] if et == "gen" else ps0, a, b, c) for et, e, a, b, c in net._pc))
    pen = 1e6*(dv**2).sum() + 2e4*dv.sum() + 1e3*(ov**2).sum() + 2e3*ov.sum() + 50*dq.sum() + 100*dp
    vio = int((dv > 1e-4).sum() + (ov > 1e-3).sum() + (dq > 1e-3).sum() + (dp > 1e-3))
    fin = np.isfinite(net._rat)
    g = np.r_[vm[lb] - .95, 1.1 - vm[lb], 1 - S[fin] / net._rat[fin], (q - net.gen.min_q_mvar.values) / 100,
              (net.gen.max_q_mvar.values - q) / 100, (ps - net.ext_grid.min_p_mw[0]) / 100, (net.ext_grid.max_p_mw[0] - ps) / 100]
    return cost + pen, dict(cost=cost, vio=vio, vm=vm, g=g, vidx=float(dv.sum() + ov.sum() + .01 * dq.sum() + .01 * dp))

def sensitivity(net, x0):
    """Finite-difference version of S_u = -gx^-1 gu: dV(load buses)/du, scaled to the full control range."""
    _, b = evaluate(net, x0); vm0 = b["vm"][net._lb]
    low = np.argsort(vm0)[:6]
    viol = np.where((vm0 < .95) | (vm0 > 1.1))[0]
    tg = viol if len(viol) else low
    M = np.zeros((len(tg), len(x0))); cs = np.zeros(len(x0))   # cs: |d cost / d u| scaled to the full range
    for j, c in enumerate(net._C):
        x = x0.copy(); step = 0.02 * (c[4] - c[3]); x[j] = min(x[j] + step, c[4]) if x[j] + step <= c[4] else x[j] - step
        d = x[j] - x0[j]
        _, r = evaluate(net, x)
        if r["vm"] is not None and d != 0:
            M[:, j] = (r["vm"][net._lb][tg] - vm0[tg]) / d * (c[4] - c[3])
            cs[j] = abs(r["cost"] - b["cost"]) / abs(d) * (c[4] - c[3])
    evaluate(net, x0)
    return [int(net._lb[t]) + 1 for t in tg], M, b, cs


def shap_analysis(net, X, Y, names):
    """Gradient-boosting surrogate per outcome + TreeSHAP; returns importance shares and beeswarm samples."""
    lo = np.array([c[3] for c in net._C], float); hi = np.array([c[4] for c in net._C], float)
    targets = {"viol": np.log1p(100 * Y[:, 0]), "cost": Y[:, 1]}; sv, r2, share = {}, {}, {}
    for t, y in targets.items():
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=.2, random_state=0)
        m = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=.05, subsample=.8, random_state=0).fit(Xa, ya)
        r2[t] = round(float(r2_score(yb, m.predict(Xb))), 3)
        sv[t] = shap.TreeExplainer(m).shap_values(X); a = np.abs(sv[t]).mean(0); share[t] = a / a.sum() * 100
    comb = (share["viol"] + share["cost"]) / 2
    top = np.argsort(-comb)[:12]; pick = np.random.default_rng(0).choice(len(X), min(120, len(X)), replace=False)
    bees = {names[j]: np.round(np.c_[(X[pick, j] - lo[j]) / (hi[j] - lo[j]), sv["viol"][pick, j], sv["cost"][pick, j]], 3).tolist() for j in top}
    return dict(imp={"viol": np.round(share["viol"], 2).tolist(), "cost": np.round(share["cost"], 2).tolist(), "comb": np.round(comb, 2).tolist()}, r2=r2, bees=bees), comb

def solve(net, x0, idx, label, kind, k):
    """OPF by SLSQP over the selected controls only (others stay at the start values)."""
    idx = np.array(idx); lo = np.array([net._C[i][3] for i in idx], float); hi = np.array([net._C[i][4] for i in idx], float)
    cache, trace = {}, []
    def ev(z):
        key = np.round(z, 12).tobytes()
        if key not in cache: x = x0.copy(); x[idx] = lo + np.clip(z, 0, 1) * (hi - lo); cache[key] = evaluate(net, x)[1]
        return cache[key]
    ng = len(evaluate(net, x0)[1]["g"])
    f = lambda z: ev(z)["cost"] / 100
    g = lambda z: ev(z).get("g", -np.ones(ng))
    cb = lambda z: trace.append(round(float(ev(z).get("vidx", 9)), 5))
    t = time.time(); z0 = (x0[idx] - lo) / (hi - lo); trace.append(round(float(ev(z0)["vidx"]), 5))
    res = minimize(f, z0, method="SLSQP", bounds=[(0, 1)] * len(idx), constraints=[{"type": "ineq", "fun": g}],
                   options=dict(maxiter=MAXIT, ftol=1e-7, eps=1e-3), callback=cb)
    b = ev(np.clip(res.x, 0, 1))
    return dict(label=label, kind=kind, k=k, dims=len(idx), vars=[net._C[i][0] for i in idx], cost=round(float(b["cost"]), 3),
                vio=int(b["vio"]), evals=len(cache), sec=round(time.time() - t, 1), trace=trace), b["vm"]

def reference_opf(scale):
    try:
        net = pn.case_ieee30(); paper_data(net); net.load[["p_mw", "q_mvar"]] *= scale
        net.bus["min_vm_pu"], net.bus["max_vm_pu"] = .95, 1.1
        net.gen["controllable"] = True; pp.runopp(net, numba=False)
        return round(float(net.res_cost), 3)
    except Exception: return None

def main():
    here = pathlib.Path(__file__).parent
    out = dict(meta=dict(case="IEEE 30-bus (MATPOWER case30 via pandapower)", samples=NS, maxit=MAXIT), scenarios=[])
    for sc in SCALES:
        net = build(sc); C = net._C; names = [c[0] for c in C]; n = len(C); x0 = np.array([c[5] for c in C], float)
        x0[:5] = np.clip(x0[:5], [c[3] for c in C[:5]], [c[4] for c in C[:5]])
        lo = np.array([c[3] for c in C], float); hi = np.array([c[4] for c in C], float)
        rows = [(x, b) for x in lo + qmc.Sobol(n, seed=1).random(NS) * (hi - lo) for b in [evaluate(net, x)[1]] if b["vm"] is not None]
        X = np.array([r[0] for r in rows]); Y = np.array([[r[1]["vidx"], r[1]["cost"]] for r in rows])
        sh, comb = shap_analysis(net, X, Y, names)
        _, M, b0, cs = sensitivity(net, x0); sens = np.abs(M).sum(0); sensc = sens / sens.sum() + cs / cs.sum()
        rs, rn, rc = np.argsort(-comb), np.argsort(-sens), np.argsort(-sensc)
        rng = np.random.default_rng(7); runs = []; vms = {}
        Pi = [j for j in range(n) if C[j][1] == "P"]; Vi = [j for j in range(n) if C[j][1] != "P"]
        print(f"load x{sc}: {len(X)} samples, R2={sh['r2']}, SHAP top5={[names[j] for j in rs[:5]]}", flush=True)
        def go(idx, lab, kind, k, exp):
            r, vm = solve(net, x0, idx, lab, kind, k); r["exp"] = exp; runs.append(r); vms[lab] = vm
            print("  ", f"[exp{exp}]", lab, r["cost"], "viol", r["vio"], f"{r['sec']}s", flush=True)
        for exp, ks, pool, base in ((1, KS, list(range(n)), []), (2, KS2, Vi, Pi)):
            sfx = " (+Pg)" if exp == 2 else ""
            for k in ks:
                for kind, lab, order in (("shap", "SHAP", rs), ("sens", "Sensitivity", rn), ("sensc", "Sens+cost", rc)):
                    go(base + [j for j in order if j in pool][:k], f"{lab} top-{k}{sfx}", kind, k, exp)
                go(base + [int(j) for j in rng.choice(pool, k, replace=False)], f"Random-{k}{sfx}", "random", k, exp)
        go(list(range(n)), "All controls", "all", n, 0)
        ok = [r for r in runs if r["vio"] == 0]; best = min(ok or runs, key=lambda r: r["cost"] if ok else r["trace"][-1])
        _, bs = evaluate(net, x0)
        out["scenarios"].append(dict(scale=sc, load_mw=round(float(net.load.p_mw.sum()), 1), start=dict(cost=round(bs["cost"], 2), vio=bs["vio"]),
            names=names, **sh, rank_shap=[names[j] for j in rs], rank_sens=[names[j] for j in rn], sens=np.round(sens / sens.sum() * 100, 2).tolist(),
            sensc=np.round(sensc / 2 * 100, 2).tolist(), rank_sensc=[names[j] for j in rc], overlap8=len(set(rs[:8]) & set(rn[:8])),
            spearman=round(float(spearmanr(comb, sens)[0]), 3), runs=runs, ref=reference_opf(sc),
            volt=dict(buses=[int(i) + 1 for i in net._lb], start=np.round(bs["vm"][net._lb], 4).tolist(),
                      best=np.round(vms[best["label"]][net._lb], 4).tolist(), label=best["label"])))
    (here / "results.json").write_text(json.dumps(out))
    tpl = here / "dashboard_template.html"
    if tpl.exists(): (here / "dashboard.html").write_text(tpl.read_text().replace("/*DATA*/null", json.dumps(out)))
    print("Done -> results.json, dashboard.html")

if __name__ == "__main__":
    main()
