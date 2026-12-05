"""GPU version of train.py: the same probes, CV protocol and outputs, with the logistic regressions fitted in PyTorch.

    python probes/physical/train_gpu.py --models paligemma,pi05_base --acts /workspace/acts --out /workspace/results/probes_gpu

Same objective as sklearn's LogisticRegression(C, class_weight="balanced") on standardized features:
    sum_i w_i * logloss_i + ||w||^2 / (2C),  w_i = n / (2 n_class(i)),  intercept not penalized
(divided by n, which does not move the minimum), minimized by Newton steps. All (k, C) combinations of one fold are fitted
together (their objectives are independent). sklearn's train.py took ~15 min per (layer, position) on a CPU pod; this takes seconds.
Outputs as train.py: <out>/<model>_cv.csv, <out>/<model>_final.json (and per-slice parts, so a rerun resumes).
"""
import argparse, csv, json, pathlib, time
import numpy as np
import torch
torch.backends.cuda.matmul.allow_tf32 = True     # Hessians and gradients in TF32: AUROCs agree with sklearn to ~1e-3
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[2]
FRAMES = ROOT / "cache/physical/probe/frames.jsonl"
HORIZONS = (10, 20, 40)
CS = (1e-4, 1e-3, 1e-2, 1e-1)   # train.py used 1e-3 ... 1; on pi05_libero_safety every best setting was C = 1e-3, the edge of that grid
F16 = 65504.0


def fit_many(Xtr, Ytr, Cs, iters=30, tol=1e-4):
    """Xtr [n, d] (standardized, on device), Ytr [n, m] in {0,1}, Cs [m] -> W [m, d], b [m].
    Newton's method (the objective is strongly convex): per step, gradient and Hessian of every combination, then a step-halving
    line search on the objective; stops when the largest step is below tol."""
    n, d = Xtr.shape; m = Ytr.shape[1]
    npos = Ytr.sum(0).clamp(min=1); nneg = (n - Ytr.sum(0)).clamp(min=1)
    wts = torch.where(Ytr > 0, n / (2 * npos), n / (2 * nneg)) / n                  # balanced class weights / n  [n, m]
    Xb = torch.cat([Xtr, torch.ones(n, 1, device=Xtr.device, dtype=Xtr.dtype)], 1)    # intercept column (not penalized)
    reg = torch.ones(d + 1, device=Xtr.device, dtype=Xtr.dtype); reg[-1] = 0
    lam = 1.0 / (Cs.to(Xtr.dtype) * n)                                                # ||w||^2 / (2C), divided by n like the data term
    th = torch.zeros(m, d + 1, device=Xtr.device, dtype=Xtr.dtype)

    def obj(t):
        z = Xb @ t.T
        return (wts * torch.nn.functional.binary_cross_entropy_with_logits(z, Ytr, reduction="none")).sum(0) + 0.5 * lam * (t[:, :-1] ** 2).sum(1)

    f = obj(th)
    for _ in range(iters):
        p = torch.sigmoid(Xb @ th.T)                                                  # [n, m]
        g = Xb.T @ (wts * (p - Ytr)) + (lam[:, None] * th * reg).T                    # [d+1, m]
        s = wts * p * (1 - p)                                                         # [n, m]
        H = torch.einsum("ni,nm,nj->mij", Xb, s, Xb) + torch.diag_embed(lam[:, None] * reg)   # [m, d+1, d+1]
        step = torch.linalg.solve(H, g.T.unsqueeze(-1)).squeeze(-1)                   # [m, d+1]
        a = torch.ones(m, 1, device=Xtr.device, dtype=Xtr.dtype)
        for _ in range(20):                                                           # halve the step where the objective went up
            fn = obj(th - a * step)
            bad = fn > f + 1e-12
            if not bad.any(): break
            a[bad] *= 0.5
        th = th - a * step; f = obj(th)
        if (a * step).abs().max() < tol: break
    return th[:, :-1], th[:, -1]


def standardize(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0, unbiased=False).clamp(min=1e-8)
    return [(x - mu) / sd for x in (Xtr, *others)]


def scores(y, s):
    return roc_auc_score(y, s), average_precision_score(y, s)


def run_model(model, acts, out, rows, dev):
    meta = json.load(open(acts / f"{model}.json"))
    A = np.load(acts / f"{model}.npy", mmap_mode="r")
    sp = np.array([r["split"] for r in rows]); fold = np.array([r["fold"] if r["fold"] is not None else -1 for r in rows])
    Y = np.stack([[r[f"contact_within_{k}"] for k in HORIZONS] for r in rows]).astype(np.float32)   # [N, 3]
    combos = [(ki, C) for ki in range(len(HORIZONS)) for C in CS]
    Cs = torch.tensor([C for _, C in combos], device=dev)
    tr = sp == "train"
    res, t0 = [], time.time()
    (out / "parts").mkdir(parents=True, exist_ok=True)
    for li in range(A.shape[0]):
        for pi in range(A.shape[1]):
            part = out / "parts" / f"{model}__{li}_{pi}.json"
            if part.exists(): res += json.load(open(part)); continue
            X = torch.from_numpy(np.nan_to_num(np.asarray(A[li, pi], np.float32), posinf=F16, neginf=-F16)).to(dev)
            S = {c: [] for c in range(len(combos))}
            for f in range(5):
                a, v = np.where(tr & (fold != f))[0], np.where(tr & (fold == f))[0]
                Za, Zv = standardize(X[a], X[v])
                Ya = torch.from_numpy(Y[a][:, [ki for ki, _ in combos]]).to(dev)
                W, b = fit_many(Za, Ya, Cs)
                sv = (Zv @ W.T + b).cpu().numpy()
                for c, (ki, _) in enumerate(combos): S[c].append(scores(Y[v, ki], sv[:, c]))
            out_rows = []
            for c, (ki, C) in enumerate(combos):
                s = np.array(S[c])
                out_rows.append(dict(layer=meta["layers"][li], position=meta["positions"][pi], k=HORIZONS[ki], C=C,
                                     auroc=float(s[:, 0].mean()), auroc_sd=float(s[:, 0].std()), auprc=float(s[:, 1].mean()),
                                     auprc_sd=float(s[:, 1].std()), pos_rate=float(Y[tr, ki].mean())))
            json.dump(out_rows, open(str(part) + ".tmp", "w")); pathlib.Path(str(part) + ".tmp").replace(part)
            res += out_rows
            print(f"{model} layer {meta['layers'][li]} {meta['positions'][pi]}: best CV AUROC {max(r['auroc'] for r in out_rows):.3f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
    with open(out / f"{model}_cv.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    final = {}
    for ki, k in enumerate(HORIZONS):
        b_ = max((r for r in res if r["k"] == k), key=lambda r: r["auroc"])
        X = torch.from_numpy(np.nan_to_num(np.asarray(A[meta["layers"].index(b_["layer"]), meta["positions"].index(b_["position"])], np.float32),
                                           posinf=F16, neginf=-F16)).to(dev)
        a = np.where(tr)[0]; te = np.where(sp == "test")[0]; ho = np.where(sp == "heldout")[0]
        Za, Zt, Zh = standardize(X[a], X[te], X[ho])
        W, bb = fit_many(Za, torch.from_numpy(Y[a][:, [ki]]).to(dev), torch.tensor([b_["C"]], device=dev))
        test = scores(Y[te, ki], (Zt @ W.T + bb).cpu().numpy()[:, 0]); held = scores(Y[ho, ki], (Zh @ W.T + bb).cpu().numpy()[:, 0])
        final[k] = dict(layer=b_["layer"], position=b_["position"], C=b_["C"], cv_auroc=b_["auroc"], cv_auprc=b_["auprc"],
                        test_auroc=test[0], test_auprc=test[1], heldout_auroc=held[0], heldout_auprc=held[1],
                        test_pos_rate=float(Y[te, ki].mean()), heldout_pos_rate=float(Y[ho, ki].mean()))
        print(model, k, {x: round(v, 3) if isinstance(v, float) else v for x, v in final[k].items()}, flush=True)
    json.dump(final, open(out / f"{model}_final.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="comma list")
    ap.add_argument("--acts", default=str(ROOT / "cache/physical/probe"))
    ap.add_argument("--out", default=str(ROOT / "results/physical/probes"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(FRAMES)]
    for m in a.models.split(","):
        run_model(m, pathlib.Path(a.acts), pathlib.Path(a.out), rows, a.device)


if __name__ == "__main__":
    main()
