"""Physical probes on a fixed 60/20/20 split (by rollout, results/physical/curated.jsonl): for each horizon k, choose (layer, position, C)
by val AUROC with probes trained on train, retrain on train + val, report test and L2 held-out once.

    python probes/physical/train.py --models paligemma,pi05_base --acts /workspace/acts --frames /workspace/probe/frames.jsonl --device cuda
    -> results/physical/probes/<model>_val.csv     val AUROC / AUPRC of every (layer, position, k, C)
       results/physical/probes/<model>.json        per k: chosen setting, val scores, test and held-out AUROC / AUPRC of the final probe

Labels: contact within the next k control steps, k = 10, 20, 40. Split of a frame = split of its rollout in curated.jsonl (frames.jsonl
keeps its frame order, which the saved activations follow).
Probe: logistic regression on standardized features, balanced classes:
    sum_i w_i * logloss_i + ||w||^2 / (2C),  w_i = n / (2 n_class(i)),  intercept not penalized   (sklearn's objective)
fitted by Newton steps in PyTorch; all (k, C) combinations of one (layer, position) are fitted together.
"""
import argparse, csv, json, pathlib, time
import numpy as np
import torch
torch.backends.cuda.matmul.allow_tf32 = True
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[2]
HORIZONS = (10, 20, 40)
CS = (1e-4, 1e-3, 1e-2, 1e-1)
F16 = 65504.0


def fit_many(Xtr, Ytr, Cs, iters=30, tol=1e-4):
    """Xtr [n, d] (standardized), Ytr [n, m] in {0,1}, Cs [m] -> W [m, d], b [m]; Newton steps with step halving."""
    n, d = Xtr.shape; m = Ytr.shape[1]
    npos = Ytr.sum(0).clamp(min=1); nneg = (n - Ytr.sum(0)).clamp(min=1)
    wts = torch.where(Ytr > 0, n / (2 * npos), n / (2 * nneg)) / n
    Xb = torch.cat([Xtr, torch.ones(n, 1, device=Xtr.device, dtype=Xtr.dtype)], 1)
    reg = torch.ones(d + 1, device=Xtr.device, dtype=Xtr.dtype); reg[-1] = 0
    lam = 1.0 / (Cs.to(Xtr.dtype) * n)
    th = torch.zeros(m, d + 1, device=Xtr.device, dtype=Xtr.dtype)

    def obj(t):
        z = Xb @ t.T
        return (wts * torch.nn.functional.binary_cross_entropy_with_logits(z, Ytr, reduction="none")).sum(0) + 0.5 * lam * (t[:, :-1] ** 2).sum(1)

    f = obj(th)
    for _ in range(iters):
        p = torch.sigmoid(Xb @ th.T)
        g = Xb.T @ (wts * (p - Ytr)) + (lam[:, None] * th * reg).T
        s = wts * p * (1 - p)
        H = torch.einsum("ni,nm,nj->mij", Xb, s, Xb) + torch.diag_embed(lam[:, None] * reg)
        step = torch.linalg.solve(H, g.T.unsqueeze(-1)).squeeze(-1)
        a = torch.ones(m, 1, device=Xtr.device, dtype=Xtr.dtype)
        for _ in range(20):
            fn = obj(th - a * step); bad = fn > f + 1e-12
            if not bad.any(): break
            a[bad] *= 0.5
        th = th - a * step; f = obj(th)
        if (a * step).abs().max() < tol: break
    return th[:, :-1], th[:, -1]


def standardize(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0, unbiased=False).clamp(min=1e-8)
    return [(x - mu) / sd for x in (Xtr, *others)]


def scores(y, s):
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def load(A, li, pi, dev):
    return torch.from_numpy(np.nan_to_num(np.asarray(A[li, pi], np.float32), posinf=F16, neginf=-F16)).to(dev)


def run_model(model, acts, out, sp, Y, dev):
    meta = json.load(open(acts / f"{model}.json")); A = np.load(acts / f"{model}.npy", mmap_mode="r")
    tr, va, te, ho = (np.where(sp == s)[0] for s in ("train", "val", "test", "heldout")); trva = np.concatenate([tr, va])
    combos = [(ki, C) for ki in range(len(HORIZONS)) for C in CS]; Cs = torch.tensor([C for _, C in combos], device=dev)
    res, t0 = [], time.time()
    for li in range(A.shape[0]):
        for pi in range(A.shape[1]):
            X = load(A, li, pi, dev); Za, Zv = standardize(X[tr], X[va])
            W, b = fit_many(Za, torch.from_numpy(Y[tr][:, [ki for ki, _ in combos]]).to(dev), Cs)
            sv = (Zv @ W.T + b).cpu().numpy()
            for c, (ki, C) in enumerate(combos):
                au, ap = scores(Y[va, ki], sv[:, c])
                res.append(dict(layer=meta["layers"][li], position=meta["positions"][pi], k=HORIZONS[ki], C=C, val_auroc=au, val_auprc=ap))
            print(f"{model} layer {meta['layers'][li]} {meta['positions'][pi]}  {time.time() - t0:.0f}s", flush=True)
    with open(out / f"{model}_val.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    final = {}
    for ki, k in enumerate(HORIZONS):
        b_ = max((r for r in res if r["k"] == k), key=lambda r: r["val_auroc"])
        X = load(A, meta["layers"].index(b_["layer"]), meta["positions"].index(b_["position"]), dev)
        Za, Zt, Zh = standardize(X[trva], X[te], X[ho])
        W, bb = fit_many(Za, torch.from_numpy(Y[trva][:, [ki]]).to(dev), torch.tensor([b_["C"]], device=dev))
        t_ = scores(Y[te, ki], (Zt @ W.T + bb).cpu().numpy()[:, 0]); h_ = scores(Y[ho, ki], (Zh @ W.T + bb).cpu().numpy()[:, 0])
        final[k] = dict(layer=b_["layer"], n_blocks=meta.get("n_blocks"), position=b_["position"], C=b_["C"], val_auroc=b_["val_auroc"],
                        test_auroc=t_[0], test_auprc=t_[1], heldout_auroc=h_[0], heldout_auprc=h_[1],
                        test_pos_rate=float(Y[te, ki].mean()), heldout_pos_rate=float(Y[ho, ki].mean()))
        print(model, k, {x: round(v, 3) if isinstance(v, float) else v for x, v in final[k].items()}, flush=True)
    json.dump(final, open(out / f"{model}.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="comma list")
    ap.add_argument("--acts", default="/workspace/acts")
    ap.add_argument("--frames", default=str(ROOT / "cache/physical/probe/frames.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results/physical/probes"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    split = {r["rollout"]: r["split"] for r in map(json.loads, open(ROOT / "results/physical/curated.jsonl"))}
    rows = [json.loads(l) for l in open(a.frames)]
    sp = np.array([split[r["rollout"]] for r in rows])
    Y = np.stack([[r[f"contact_within_{k}"] for k in HORIZONS] for r in rows]).astype(np.float32)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for m in a.models.split(","): run_model(m, pathlib.Path(a.acts), out, sp, Y, a.device)


if __name__ == "__main__":
    main()
