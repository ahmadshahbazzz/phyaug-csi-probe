"""PhyAug-style probe on CSI-HAR (cross-user shift).

Question: can a physics model of the shift, fitted from a few UNLABELED windows of a new
user, close the leave-one-user-out gap the way PhyAug does for microphones?
Physics model here: per-subcarrier multiplicative gain (a new person/position changes
the multipath, i.e. the channel frequency response), estimated as
g(f) = mean target amplitude(f) / mean source amplitude(f) from k unlabeled windows.

Methods, per held-out user, 3 seeds, same loader/models as the IEEE Access repo:
  base     : train on other users, test on held-out user (k=0 LOUO)
  rand_aug : source + random smooth per-subcarrier gains (no target info; control)
  phyaug_k : source + source*g_hat (g_hat from k unlabeled target windows), retrain
  align_k  : no retraining; divide each domain by its own per-subcarrier mean
             (train domains by theirs, target by k unlabeled windows). F floats on device.
  label_k  : k LABELED target windows added (reference, as in the paper)
Usage: python probe.py <CSI-HAR root dir> <out dir>
"""
import sys, re, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

T = 64; EPOCHS = 50; SEEDS = 3; KS = [5, 10, 40]
torch.set_num_threads(4)


def load_raw(root):
    files = [p for p in root.rglob("*_A.csv") if not p.name.startswith("Annotation")]
    acts = sorted({p.parent.name for p in files}); lmap = {a: i for i, a in enumerate(acts)}
    X, y, U = [], [], []
    for p in files:
        try: a = np.genfromtxt(str(p), delimiter=",")
        except Exception: continue
        if a.ndim == 1: a = a.reshape(-1, 1)
        if a.shape[0] < 2 or a.shape[1] < 2: continue
        idx = np.linspace(0, a.shape[0] - 1, T).astype(int)
        X.append(a[idx, :].astype(np.float32)); y.append(lmap[p.parent.name])
        m = re.search(r"user_(\d+)_", p.name); U.append(int(m.group(1)) if m else 0)
    X = np.asarray(X, np.float32)
    print(f"raw {X.shape} classes={acts} min={X.min():.2f} max={X.max():.2f}", flush=True)
    return X, np.asarray(y), np.asarray(U), acts


def norm(X):  # identical per-sample z-score to the paper's loader
    m = X.mean(axis=(1, 2), keepdims=True); s = X.std(axis=(1, 2), keepdims=True) + 1e-8
    return ((X - m) / s).astype(np.float32)


def resp(X):  # per-subcarrier mean amplitude ("frequency response")
    return np.abs(X).mean(axis=(0, 1)) + 1e-6


def feats(X):
    mn, mx = X.min(1), X.max(1)
    return np.concatenate([X.mean(1), X.std(1), mn, mx, mx - mn], 1)


class TinyCNN(nn.Module):  # same topology as TinyCNN32 in the repo
    def __init__(s, F, n, ch=32):
        super().__init__()
        s.c1 = nn.Conv1d(F, ch, 7, padding=3); s.c2 = nn.Conv1d(ch, ch * 2, 5, padding=2); s.fc = nn.Linear(ch * 2, n)
    def forward(s, x):
        x = x.transpose(1, 2); x = torch.relu(s.c1(x)); x = nn.functional.max_pool1d(x, 2)
        x = torch.relu(s.c2(x)); return s.fc(x.mean(-1))


def cnn_acc(Xtr, ytr, Xte, yte, seed, ncls):
    torch.manual_seed(seed); np.random.seed(seed)
    m = TinyCNN(Xtr.shape[2], ncls); opt = torch.optim.Adam(m.parameters(), 1e-3)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    for _ in range(EPOCHS):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 64):
            b = perm[i:i + 64]; opt.zero_grad()
            nn.functional.cross_entropy(m(Xt[b]), yt[b]).backward(); opt.step()
    with torch.no_grad(): pred = m(torch.tensor(Xte)).argmax(-1).numpy()
    return float((pred == yte).mean())


def rf_acc(Xtr, ytr, Xte, yte, seed):
    c = RandomForestClassifier(n_estimators=20, max_depth=10, random_state=seed, n_jobs=-1)
    c.fit(feats(Xtr), ytr); return float((c.predict(feats(Xte)) == yte).mean())


def smooth_gain(F, rng, scale):  # random low-order smooth curve over subcarriers
    x = np.linspace(-1, 1, F); c = rng.normal(0, scale, 4)
    return np.exp(c[0] + c[1] * x + c[2] * x ** 2 + c[3] * x ** 3).astype(np.float32)


if __name__ == "__main__":
    root, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    X, Y, U, acts = load_raw(root); ncls = int(Y.max()) + 1; F = X.shape[2]
    users = sorted(set(U.tolist())); res = {}
    def add(key, model, v): res.setdefault(key, {}).setdefault(model, []).append(v)
    t0 = time.time()
    for u in users:
        src = U != u; Xs, ys, Us = X[src], Y[src], U[src]; Xu, yu = X[U == u], Y[U == u]
        # spread of true per-user log-gain vs pooled source: sets random-aug scale fairly
        lg = [np.log(resp(X[U == v]) / resp(Xs)) for v in users]; scale = float(np.std(lg))
        for s in range(SEEDS):
            rng = np.random.RandomState(s); idx = rng.permutation(len(Xu))
            Xte_all, yte_all = Xu[idx[40:]], yu[idx[40:]]  # fixed test set for every method (k<=40)
            # base
            add("base", "cnn", cnn_acc(norm(Xs), ys, norm(Xte_all), yte_all, s, ncls)); add("base", "rf", rf_acc(norm(Xs), ys, norm(Xte_all), yte_all, s))
            # random smooth gains (control, no target info)
            Xr = np.stack([x * smooth_gain(F, rng, scale) for x in Xs])
            Xa = norm(np.concatenate([Xs, Xr])); ya = np.concatenate([ys, ys])
            add("rand_aug", "cnn", cnn_acc(Xa, ya, norm(Xte_all), yte_all, s, ncls)); add("rand_aug", "rf", rf_acc(Xa, ya, norm(Xte_all), yte_all, s))
            for k in KS:
                unl = Xu[idx[:k]]; rt = resp(unl)  # k UNLABELED target windows
                # PhyAug-style: per-source-user gain, transform source data, retrain
                Xg = np.concatenate([Xs[Us == v] * (rt / resp(Xs[Us == v])) for v in users if v != u])
                yg = np.concatenate([ys[Us == v] for v in users if v != u])
                Xa = norm(np.concatenate([Xs, Xg])); ya = np.concatenate([ys, yg])
                add(f"phyaug_{k}", "cnn", cnn_acc(Xa, ya, norm(Xte_all), yte_all, s, ncls)); add(f"phyaug_{k}", "rf", rf_acc(Xa, ya, norm(Xte_all), yte_all, s))
                # alignment: each domain divided by its own response (no retraining needed on device)
                Xs_al = np.concatenate([Xs[Us == v] / resp(Xs[Us == v]) for v in users if v != u])
                ys_al = np.concatenate([ys[Us == v] for v in users if v != u])
                add(f"align_{k}", "cnn", cnn_acc(norm(Xs_al), ys_al, norm(Xte_all / rt), yte_all, s, ncls)); add(f"align_{k}", "rf", rf_acc(norm(Xs_al), ys_al, norm(Xte_all / rt), yte_all, s))
                # labeled reference
                lab = idx[:k]; Xl = norm(np.concatenate([Xs, Xu[lab]])); yl = np.concatenate([ys, yu[lab]])
                add(f"label_{k}", "cnn", cnn_acc(Xl, yl, norm(Xte_all), yte_all, s, ncls)); add(f"label_{k}", "rf", rf_acc(Xl, yl, norm(Xte_all), yte_all, s))
            print(f"user {u} seed {s} done ({time.time()-t0:.0f}s)", flush=True)

    summary = {k: {m: [round(100 * np.mean(v), 1), round(100 * np.std(v), 1)] for m, v in d.items()} for k, d in res.items()}
    json.dump({"summary": summary, "raw": res, "classes": acts, "shape": list(X.shape), "users": users}, open(out / "results.json", "w"), indent=1)
    print(f"\n{'method':12s} {'TinyCNN %':>12s} {'RF %':>12s}")
    for k, d in summary.items(): print(f"{k:12s} {d['cnn'][0]:6.1f}±{d['cnn'][1]:<4} {d['rf'][0]:6.1f}±{d['rf'][1]:<4}")
