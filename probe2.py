"""Follow-up to probe.py: (1) where does the cross-user shift live? (2) a motion-tempo
physics model (time scaling, the Doppler side) fitted from k unlabeled target windows.

(1) user-ID diagnostic (5-fold CV, RF): tell the 3 users apart from
    (a) static per-subcarrier response only (52 means, after per-sample global scaling), vs
    (b) temporal dynamics only (per-subcarrier std of first difference + dominant frequency).
(2) tempo_k: estimate each domain's dominant motion frequency (power-weighted mean frequency
    of the detrended amplitude, averaged over subcarriers) from k UNLABELED target windows;
    time-warp each source user's windows by r = f_target / f_source_user; train on source +
    warped source.  rand_warp: random warp factors with the same spread (control).
Usage: python probe2.py <CSI-HAR root> <out dir>
"""
import sys, json, numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
sys.path.insert(0, str(Path(__file__).parent))
from probe import load_raw, norm, cnn_acc, rf_acc, T  # noqa: E402

root, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
X, Y, U, acts = load_raw(root); ncls = int(Y.max()) + 1; users = sorted(set(U.tolist()))
Xn = norm(X)

# ---- (1) where is the shift? ----
static = Xn.mean(1)
d = np.diff(Xn, axis=1)
spec = np.abs(np.fft.rfft(Xn - Xn.mean(1, keepdims=True), axis=1)) ** 2
fr = np.arange(spec.shape[1])
domf = (spec * fr[None, :, None]).sum(1) / (spec.sum(1) + 1e-9)
dyn = np.concatenate([d.std(1), domf], 1)
rf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)
uid_static = cross_val_score(rf, static, U, cv=5).mean()
uid_dyn = cross_val_score(rf, dyn, U, cv=5).mean()
act_static = cross_val_score(rf, static, Y, cv=5).mean()
act_dyn = cross_val_score(rf, dyn, Y, cv=5).mean()
diag = {"userID_from_static_response": round(100 * uid_static, 1), "userID_from_dynamics": round(100 * uid_dyn, 1),
        "activity_from_static_response": round(100 * act_static, 1), "activity_from_dynamics": round(100 * act_dyn, 1),
        "chance_user": round(100 / 3, 1), "chance_activity": round(100 / 7, 1)}
print("diagnostic", diag, flush=True)


# ---- (2) tempo model ----
def tempo(Xd):  # power-weighted mean motion frequency, averaged over subcarriers and windows
    s = np.abs(np.fft.rfft(Xd - Xd.mean(1, keepdims=True), axis=1)) ** 2
    f = np.arange(s.shape[1]); return float(((s * f[None, :, None]).sum(1) / (s.sum(1) + 1e-9)).mean())


def warp(x, r):  # time-scale a (T,F) window by r (>1 = faster motion), edge-padded
    src = np.clip((np.arange(T) - T / 2) * r + T / 2, 0, T - 1)
    return np.stack([np.interp(src, np.arange(T), x[:, j]) for j in range(x.shape[1])], 1).astype(np.float32)


KS = [5, 10, 40]; SEEDS = 3; res = {}
def add(k, m, v): res.setdefault(k, {}).setdefault(m, []).append(v)
ratios = []
for u in users:
    src = U != u; Xs, ys, Us = Xn[src], Y[src], U[src]; Xu, yu = Xn[U == u], Y[U == u]
    true_r = {v: tempo(Xu) / tempo(Xn[U == v]) for v in users if v != u}; ratios += list(true_r.values())
    spread = float(np.std(np.log(list(true_r.values()))) + 0.05)
    for s in range(SEEDS):
        rng = np.random.RandomState(s); idx = rng.permutation(len(Xu)); Xte, yte = Xu[idx[40:]], yu[idx[40:]]
        Xr = np.stack([warp(x, float(np.exp(rng.normal(0, spread)))) for x in Xs])
        Xa = np.concatenate([Xs, Xr]); ya = np.concatenate([ys, ys])
        add("rand_warp", "cnn", cnn_acc(Xa, ya, Xte, yte, s, ncls)); add("rand_warp", "rf", rf_acc(Xa, ya, Xte, yte, s))
        for k in KS:
            ft = tempo(Xu[idx[:k]])  # k UNLABELED target windows
            Xw = np.concatenate([np.stack([warp(x, ft / tempo(Xs[Us == v])) for x in Xs[Us == v]]) for v in users if v != u])
            yw = np.concatenate([ys[Us == v] for v in users if v != u])
            Xa = np.concatenate([Xs, Xw]); ya = np.concatenate([ys, yw])
            add(f"tempo_{k}", "cnn", cnn_acc(Xa, ya, Xte, yte, s, ncls)); add(f"tempo_{k}", "rf", rf_acc(Xa, ya, Xte, yte, s))
        print(f"user {u} seed {s} done", flush=True)

summary = {k: {m: [round(100 * np.mean(v), 1), round(100 * np.std(v), 1)] for m, v in d_.items()} for k, d_ in res.items()}
json.dump({"diagnostic": diag, "tempo_ratios_target_over_source": [round(r, 3) for r in ratios], "summary": summary, "raw": res},
          open(out / "results2.json", "w"), indent=1)
print("tempo ratios", [round(r, 3) for r in ratios])
for k, d_ in summary.items(): print(f"{k:10s} cnn {d_['cnn'][0]:5.1f}±{d_['cnn'][1]:<4} rf {d_['rf'][0]:5.1f}±{d_['rf'][1]}")
