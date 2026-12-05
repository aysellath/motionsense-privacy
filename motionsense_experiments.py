"""MotionSense experiments: smartphone motion-sensor privacy (re-identification, activity, gender).

Usage (Colab or local, Python 3, numpy/scipy/pandas/scikit-learn/matplotlib):
    python motionsense_experiments.py run       # E1/E2/E3 for seeds 42-44, saves out/*.npz  (~50 min on 2 cores)
    python motionsense_experiments.py analyze   # participant-level stats, bootstrap, Wilcoxon, DE -> results.json
The script clones github.com/mmalekzadeh/motion-sense and unzips A_DeviceMotion_data.zip automatically.
"""
import os, sys, glob, re, json, time, subprocess, zipfile
import numpy as np, pandas as pd
from scipy.signal import resample_poly
from scipy.stats import skew, kurtosis
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import precision_recall_fscore_support

def ensure_data():
    root = "extract/A_DeviceMotion_data"
    if os.path.isdir(root):
        return root
    if not os.path.isdir("motion-sense"):
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/mmalekzadeh/motion-sense.git"])
    zipfile.ZipFile("motion-sense/data/A_DeviceMotion_data.zip").extractall("extract")
    return root

GROUPS = {
    "att": ["attitude.roll", "attitude.pitch", "attitude.yaw"],
    "grav": ["gravity.x", "gravity.y", "gravity.z"],
    "gyro": ["rotationRate.x", "rotationRate.y", "rotationRate.z"],
    "acc": ["userAcceleration.x", "userAcceleration.y", "userAcceleration.z"],
}
ORDER = ["acc", "gyro", "grav", "att"]
ACT = {"dws": 0, "ups": 1, "wlk": 2, "jog": 3, "sit": 4, "std": 5}


ROOT = ensure_data()


def load_series():
    """returns list of dict(sub, act, trial, X[T,12]) in ORDER-group channel order"""
    cols = [c for g in ORDER for c in GROUPS[g]]
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, "*_*"))):
        name = os.path.basename(d)
        a, t = name.split("_")
        for f in sorted(glob.glob(os.path.join(d, "sub_*.csv"))):
            s = int(re.search(r"sub_(\d+)", f).group(1))
            df = pd.read_csv(f, index_col=0)
            out.append(dict(sub=s, act=ACT[a], trial=int(t), X=df[cols].to_numpy(float)))
    return out


def add_norms(X, groups):
    """X: [T, 3*len(groups)] -> append L2 norm of each group -> [T, 4*len(groups)]"""
    ex = [np.linalg.norm(X[:, 3 * i:3 * i + 3], axis=1, keepdims=True) for i in range(len(groups))]
    return np.hstack([X] + ex)


def features(W):
    """W: [N, L, C] -> [N, C*11]"""
    N, L, C = W.shape
    q1, med, q3 = np.percentile(W, [25, 50, 75], axis=1)
    F = [W.mean(1), W.std(1), W.min(1), W.max(1), med, q3 - q1, (W ** 2).mean(1),
         np.nan_to_num(skew(W, axis=1)), np.nan_to_num(kurtosis(W, axis=1))]
    sp = np.abs(np.fft.rfft(W - W.mean(1, keepdims=True), axis=1)) ** 2
    dom = sp.argmax(1) / L  # dominant frequency in cycles/sample (normalised)
    tot = sp.sum(1)
    F += [dom, tot / L]
    return np.concatenate(F, axis=1).astype(np.float32)


def build(series, freq, groups, sigma_k=0.0, rng=None, sigma=None):
    """Return X, meta for one configuration.
    groups: list of group names (subset of ORDER) to use. Noise (k*sigma, per channel,
    sigma from whole dataset) is added to the raw channels BEFORE norms/resampling."""
    gi = [ORDER.index(g) for g in groups]
    Xs, M = [], []
    L = int(2.56 * freq)
    step = max(L // 2, 1)
    down = int(round(50 / freq))
    for s in series:
        X = s["X"][:, np.concatenate([np.arange(3 * i, 3 * i + 3) for i in gi])]
        if sigma_k > 0:  # noise std = k * std of the channel within this very session
            X = X + rng.normal(0, 1, X.shape) * (sigma_k * X.std(0, keepdims=True))
        X = add_norms(X, groups)
        if down > 1:
            X = resample_poly(X, 1, down, axis=0)
        n = (len(X) - L) // step + 1
        if n <= 0:
            continue
        idx = np.arange(L)[None, :] + step * np.arange(n)[:, None]
        Xs.append(features(X[idx]))
        M.append(np.column_stack([np.full(n, s["sub"]), np.full(n, s["act"]), np.full(n, s["trial"]), np.arange(n)]))
    return np.vstack(Xs), np.vstack(M)


def channel_sigma(series):
    allx = np.vstack([s["X"] for s in series])
    return allx.std(0)


SEEDS = [42, 43, 44]
OUT = "out"
os.makedirs(OUT, exist_ok=True)
GENDER = {1: 1, 2: 1, 3: 0, 4: 1, 5: 0, 6: 1, 7: 0, 8: 0, 9: 1, 10: 0, 11: 1, 12: 1, 13: 1, 14: 1, 15: 1, 16: 0,
          17: 1, 18: 0, 19: 0, 20: 1, 21: 1, 22: 1, 23: 0, 24: 0}  # 1 = male (data_subjects_info.csv)

# name: (freq, groups, noise_k)
CONFIGS = {
    "f50_all": (50, ORDER, 0), "f25_all": (25, ORDER, 0), "f10_all": (10, ORDER, 0),
    "f5_all": (5, ORDER, 0), "f2_all": (2, ORDER, 0),
    "acc": (50, ["acc"], 0), "gyro": (50, ["gyro"], 0), "accgyro": (50, ["acc", "gyro"], 0),
    "n0.25": (50, ["acc", "gyro"], 0.25), "n0.5": (50, ["acc", "gyro"], 0.5),
    "n1": (50, ["acc", "gyro"], 1.0), "n2": (50, ["acc", "gyro"], 2.0),
    "f2_accgyro": (2, ["acc", "gyro"], 0),
}
T1G_CONFIGS = {"f50_all", "f2_all", "accgyro", "n2"}
T1G_SEEDS = {42, 43, 44}


def rf(seed):
    return RandomForestClassifier(150, random_state=seed, n_jobs=2)


def run_main():
    ser = load_series()
    sigma = None
    cache = {}
    for seed in SEEDS:
        for name, (freq, groups, k) in CONFIGS.items():
            fn = f"{OUT}/{name}_{seed}.npz"
            if os.path.exists(fn):
                continue
            t0 = time.time()
            rng = np.random.default_rng(seed)
            if k == 0:
                if name not in cache:
                    cache[name] = build(ser, freq, groups)
                X, M = cache[name]
            else:
                X, M = build(ser, freq, groups, sigma_k=k, rng=rng, sigma=sigma)
            sub, act, trial = M[:, 0], M[:, 1], M[:, 2]
            test = (trial >= 11) & ~((sub == 1) & (act == 4) & (trial == 13))
            res = dict(sub_te=sub[test], act_te=act[test], trial_te=trial[test])
            m = rf(seed).fit(X[~test], act[~test]); res["t1_pred"] = m.predict(X[test])
            m = rf(seed).fit(X[~test], sub[~test]); res["t2_pred"] = m.predict(X[test])
            g = np.array([GENDER[s] for s in sub])
            oof = np.zeros(len(g), int)
            for tr, te in GroupKFold(5, shuffle=True, random_state=seed).split(X, g, sub):
                oof[te] = rf(seed).fit(X[tr], g[tr]).predict(X[te])
            res.update(t3_pred=oof, t3_true=g, t3_sub=sub)
            if name in T1G_CONFIGS and seed in T1G_SEEDS:
                oofa = np.zeros(len(g), int)
                for tr, te in GroupKFold(5, shuffle=True, random_state=seed).split(X, act, sub):
                    oofa[te] = rf(seed).fit(X[tr], act[tr]).predict(X[te])
                res.update(t1g_pred=oofa, t1g_true=act, t1g_sub=sub)
            np.savez_compressed(fn, **res)
            print(f"{name} seed {seed}: T1 {np.mean(res['t1_pred'] == act[test]):.3f} "
                  f"T2 {np.mean(res['t2_pred'] == sub[test]):.3f} T3 {np.mean(oof == g):.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)





RNG = np.random.default_rng(2026)
B = 5000
CH = {"T1": 1 / 6, "T2": 1 / 24}


def load(cfg):
    R = {}
    for f in sorted(glob.glob(f"{OUT}/{cfg}_*.npz")):
        seed = int(f.split("_")[-1][:-4])
        R[seed] = dict(np.load(f))
    return R


def na(acc, base):
    return (acc - base) / (1 - base)


def per_part(sub, ok, P=range(1, 25)):
    c = np.array([ok[sub == p].sum() for p in P], float)
    n = np.array([(sub == p).sum() for p in P], float)
    return c, n


def agg_task(R, task):
    """-> per-seed accuracy list, pooled per-participant correct/n summed over seeds"""
    accs, C, N = [], np.zeros(24), np.zeros(24)
    for s, r in R.items():
        if task == "T1":
            ok = r["t1_pred"] == r["act_te"]; sub = r["sub_te"]
        elif task == "T2":
            ok = r["t2_pred"] == r["sub_te"]; sub = r["sub_te"]
        elif task == "T3":
            ok = r["t3_pred"] == r["t3_true"]; sub = r["t3_sub"]
        elif task == "T1g":
            if "t1g_pred" not in r:
                continue
            ok = r["t1g_pred"] == r["t1g_true"]; sub = r["t1g_sub"]
        accs.append(ok.mean())
        c, n = per_part(sub, ok)
        C += c; N += n
    return np.array(accs), C, N


def boot_idx():
    return RNG.integers(0, 24, size=(B, 24))


IDX = boot_idx()


def boot_acc(C, N):
    return (C[IDX].sum(1) / N[IDX].sum(1))


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def analyze_main():
    cfgs = sorted({os.path.basename(f).rsplit("_", 1)[0] for f in glob.glob(f"{OUT}/*.npz")})
    res = {}
    data = {c: load(c) for c in cfgs}
    # --- main table: seeds mean/sd, cluster-bootstrap CI --------------------------------
    for c in cfgs:
        R = data[c]
        d = {"n_seeds": len(R)}
        for t in ["T1", "T2", "T3", "T1g"]:
            accs, C, N = agg_task(R, t)
            if len(accs) == 0:
                continue
            bs = boot_acc(C, N)
            pa = C / N
            d[t] = dict(mean=float(accs.mean()), sd=float(accs.std(ddof=1)) if len(accs) > 1 else None,
                        ci=ci(bs), per_part_mean=float(pa.mean()), per_part_sd=float(pa.std(ddof=1)),
                        per_part_min=float(pa.min()), per_part_max=float(pa.max()),
                        per_part=[float(x) for x in pa], n_seeds=len(accs))
        res[c] = d
    # --- macro P/R/F1 (mean over seeds) -------------------------------------------------
    for c in cfgs:
        R = data[c]
        for t, (yk, pk, tk) in {"T1": ("act_te", "t1_pred", None), "T2": ("sub_te", "t2_pred", None),
                                "T3": ("t3_true", "t3_pred", None)}.items():
            ps = [precision_recall_fscore_support(r[yk], r[pk], average="macro", zero_division=0)[:3] for r in R.values()]
            res[c][t]["prf_macro"] = [float(x) for x in np.mean(ps, axis=0)]
    # --- class balance / chance baselines ----------------------------------------------
    r0 = data["f50_all"][42]
    act_te = r0["act_te"]; sub_te = r0["sub_te"]
    res["baseline"] = dict(
        t1_majority=float(np.bincount(act_te).max() / len(act_te)),
        t1_class_share=[float(x) for x in np.bincount(act_te) / len(act_te)],
        t2_majority=float(np.bincount(sub_te)[1:].max() / len(sub_te)),
        t3_window_male_share=float(r0["t3_true"].mean()),
        t3_participant_male_share=14 / 24,
        n_test_windows=int(len(act_te)), n_all_windows=int(len(r0["t3_true"])))
    # --- participant-level gender (majority vote of windows per participant) ------------
    for c in cfgs:
        ks = []
        for s, r in data[c].items():
            k = 0
            for p in range(1, 25):
                m = r["t3_sub"] == p
                pred = int(r["t3_pred"][m].mean() >= 0.5)
                k += int(pred == r["t3_true"][m][0])
            ks.append(k)
        pv = [float(stats.binomtest(k, 24, 14 / 24, alternative="greater").pvalue) for k in ks]
        res[c]["T3_participant"] = dict(k=ks, acc=[k / 24 for k in ks], p_binom=pv)
    # --- paired tests across participants -----------------------------------------------
    def paired(a, b, task, label):
        _, Ca, Na = agg_task(data[a], task); _, Cb, Nb = agg_task(data[b], task)
        pa, pb = Ca / Na, Cb / Nb
        diff = pa - pb
        w = stats.wilcoxon(pa, pb, alternative="two-sided")
        bd = boot_acc(Ca, Na) - boot_acc(Cb, Nb)
        return dict(label=label, a=a, b=b, task=task, mean_diff_pp=float(100 * (Ca.sum() / Na.sum() - Cb.sum() / Nb.sum())),
                    ci_pp=[float(100 * np.percentile(bd, 2.5)), float(100 * np.percentile(bd, 97.5))],
                    wilcoxon_W=float(w.statistic), wilcoxon_p=float(w.pvalue),
                    n_better=int((diff > 0).sum()), n_worse=int((diff < 0).sum()), n_tie=int((diff == 0).sum()))
    tests = []
    pairs = [("f50_all", "f2_all", "T1"), ("f50_all", "f2_all", "T2"), ("f50_all", "f2_all", "T3"),
             ("f50_all", "f10_all", "T1"), ("f50_all", "f10_all", "T2"), ("f50_all", "f25_all", "T2"),
             ("f50_all", "f5_all", "T2"),
             ("accgyro", "n2", "T1"), ("accgyro", "n2", "T2"), ("accgyro", "n2", "T3"),
             ("accgyro", "f2_accgyro", "T1"), ("accgyro", "f2_accgyro", "T2"),
             ("accgyro", "acc", "T2"), ("accgyro", "gyro", "T2"), ("gyro", "acc", "T2"), ("gyro", "acc", "T1"),
             ("f50_all", "accgyro", "T2"), ("f50_all", "accgyro", "T3"), ("accgyro", "f50_all", "T3"),
             ("f50_all", "f2_all", "T1g"), ("accgyro", "n2", "T1g")]
    for a, b, t in pairs:
        if a in data and b in data:
            try:
                tests.append(paired(a, b, t, f"{a} vs {b}"))
            except Exception as e:
                tests.append(dict(a=a, b=b, task=t, error=str(e)))
    res["tests"] = tests
    # --- T2 above chance (per-participant recall vs 1/24) --------------------------------
    chance = {}
    for c in cfgs:
        pa = np.array(res[c]["T2"]["per_part"])
        w = stats.wilcoxon(pa - 1 / 24, alternative="greater")
        chance[c] = dict(p=float(w.pvalue), n_above=int((pa > 1 / 24).sum()),
                         lift=float(res[c]["T2"]["mean"] / (1 / 24)))
    res["T2_vs_chance"] = chance
    # --- DE with participant-cluster bootstrap -------------------------------------------
    def de(base, dfn, tag):
        out = dict(tag=tag, base=base, defended=dfn)
        _, Cr0, Nr0 = agg_task(data[base], "T2"); _, Cr1, Nr1 = agg_task(data[dfn], "T2")
        _, Cu0, Nu0 = agg_task(data[base], "T1"); _, Cu1, Nu1 = agg_task(data[dfn], "T1")
        dR = na(boot_acc(Cr0, Nr0), CH["T2"]) - na(boot_acc(Cr1, Nr1), CH["T2"])
        dU = na(boot_acc(Cu0, Nu0), CH["T1"]) - na(boot_acc(Cu1, Nu1), CH["T1"])
        pr = na(Cr0.sum() / Nr0.sum(), CH["T2"]) - na(Cr1.sum() / Nr1.sum(), CH["T2"])
        pu = na(Cu0.sum() / Nu0.sum(), CH["T1"]) - na(Cu1.sum() / Nu1.sum(), CH["T1"])
        out.update(dNA_risk=float(pr), dNA_risk_ci=ci(dR), dNA_util=float(pu), dNA_util_ci=ci(dU),
                   DE_point=float(pr / pu) if pu > 0 else None,
                   frac_dU_le_0=float((dU <= 0).mean()), frac_dR_le_0=float((dR <= 0).mean()))
        ok = dU > 0
        out["DE_boot_median_valid"] = float(np.median(dR[ok] / dU[ok])) if ok.any() else None
        out["DE_boot_ci_valid"] = ci(dR[ok] / dU[ok]) if ok.sum() > 50 else None
        return out
    des = []
    for base, dfn, tag in [("f50_all", "f2_all", "freq 50->2Hz (all ch)"), ("accgyro", "f2_accgyro", "freq 50->2Hz (acc+gyro)"),
                           ("accgyro", "n0.25", "noise 0->0.25"), ("accgyro", "n0.5", "noise 0->0.5"),
                           ("accgyro", "n1", "noise 0->1"), ("accgyro", "n2", "noise 0->2"),
                           ("f50_all", "f10_all", "freq 50->10Hz (all ch)"), ("f50_all", "f5_all", "freq 50->5Hz (all ch)")]:
        if base in data and dfn in data:
            des.append(de(base, dfn, tag))
    res["DE"] = des
    json.dump(res, open("results.json", "w"), indent=1)
    print("ok", len(cfgs), "configs")





if __name__ == "__main__":
    {"run": run_main, "analyze": analyze_main}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
