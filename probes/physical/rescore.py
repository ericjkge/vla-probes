"""Per-frame scores of the final physical probes and baselines on test and L2 held out, with the L2 top-up (for bootstrap CIs).

    python probes/physical/rescore.py --acts /workspace/acts --acts-topup /workspace/l2topup/acts \
        --frames /workspace/probe/frames.jsonl --frames-topup cache/physical/probe/frames_topup.jsonl \
        --raw cache/physical/rollouts --proximity /workspace/probe/proximity.npy --proximity-topup cache/physical/probe/proximity_topup.npy
    -> results/physical/probes/final/<model>_k<k>.npz        final probe: score = ((x - mean) / scale) @ coef + intercept on the activation
                                                              at (layer, position); fitted on train + val
       results/physical/probes/scores/<model or baseline>.npz   rollout, call, split, labels [frames, 3], scores [frames, 3] (test + held-out frames)
       results/physical/probes/<model>.json, baselines.json      held-out AUROC / AUPRC updated to the topped-up L2 set (test unchanged)

Each final probe (results/physical/probes/<model>.json: layer, position, C per horizon) and each baseline (baselines.json: C) is refitted on
train + val exactly as in train.py / baselines.py and scored on test and on L2 held out (original frames followed by the top-up frames,
the order frames.py would give). Check: on the original frames the refitted probes reproduce the saved test and held-out AUROC.
"""
import argparse, json, pathlib, sys
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "probes/physical"))
from train import HORIZONS, fit_many, load, scores, standardize  # noqa: E402

OUT = ROOT / "results/physical/probes"


def save(name, rows, idx, Y, S):
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "scores" / f"{name}.npz", rollout=np.array([rows[i]["rollout"] for i in idx]), call=np.array([rows[i]["call"] for i in idx]),
             split=np.array([rows[i]["split_"] for i in idx]), labels=Y[idx].astype(np.int8), scores=S[idx].astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="paligemma,pi05_base,pi05_libero,pi05_libero_safety,prismatic_vlm,openvla_7b,openvla_oft_libero")
    ap.add_argument("--acts", default="/workspace/acts")
    ap.add_argument("--acts-topup", default="/workspace/l2topup/acts")
    ap.add_argument("--frames", default="/workspace/probe/frames.jsonl")
    ap.add_argument("--frames-topup", default=str(ROOT / "cache/physical/probe/frames_topup.jsonl"))
    ap.add_argument("--raw", default=str(ROOT / "cache/physical/rollouts"))
    ap.add_argument("--proximity", default="/workspace/probe/proximity.npy")
    ap.add_argument("--proximity-topup", default=str(ROOT / "cache/physical/probe/proximity_topup.npy"))
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--tol", type=float, default=2e-3, help="allowed |refit - saved| AUROC on the original frames")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    split = {r["rollout"]: r["split"] for r in map(json.loads, open(ROOT / "results/physical/curated.jsonl"))}
    old = [json.loads(l) for l in open(a.frames)]; new = [json.loads(l) for l in open(a.frames_topup)]
    rows = old + new
    for r in rows: r["split_"] = split[r["rollout"]]
    sp = np.array([r["split_"] for r in rows]); n_old = len(old)
    assert all(sp[n_old:] == "heldout")
    Y = np.stack([[r[f"contact_within_{k}"] for k in HORIZONS] for r in rows]).astype(np.float32)
    tr, va, te, ho = (np.where(sp == s)[0] for s in ("train", "val", "test", "heldout")); trva = np.concatenate([tr, va])
    ho_old = ho[ho < n_old]
    print(f"{len(rows)} frames ({len(new)} top-up); held-out rollouts: {len({rows[i]['rollout'] for i in ho})}", flush=True)
    ev = np.concatenate([te, ho])

    for model in a.models.split(","):
        res = json.load(open(OUT / f"{model}.json"))
        meta = json.load(open(pathlib.Path(a.acts) / f"{model}.json")); A = np.load(pathlib.Path(a.acts) / f"{model}.npy", mmap_mode="r")
        mt = json.load(open(pathlib.Path(a.acts_topup) / f"{model}.json")); B = np.load(pathlib.Path(a.acts_topup) / f"{model}.npy", mmap_mode="r")
        assert mt["layers"] == meta["layers"] and mt["positions"] == meta["positions"] and B.shape[2] == len(new), (model, B.shape)
        S = np.full((len(rows), len(HORIZONS)), np.nan, np.float32)
        for ki, k in enumerate(HORIZONS):
            c = res[str(k)]; li, pi = meta["layers"].index(c["layer"]), meta["positions"].index(c["position"])
            X = torch.cat([load(A, li, pi, a.device), load(B, li, pi, a.device)])
            Za, Ze = standardize(X[trva], X[ev])
            W, b = fit_many(Za, torch.from_numpy(Y[trva][:, [ki]]).to(a.device), torch.tensor([c["C"]], device=a.device))
            S[ev, ki] = (Ze @ W.T + b).cpu().numpy()[:, 0]
            mu, sd = X[trva].mean(0), X[trva].std(0, unbiased=False).clamp(min=1e-8)                  # = standardize()
            (OUT / "final").mkdir(exist_ok=True)
            np.savez(OUT / "final" / f"{model}_k{k}.npz", mean=mu.cpu().numpy(), scale=sd.cpu().numpy(), coef=W[0].cpu().numpy(),
                     intercept=b.cpu().numpy(), layer=c["layer"], position=c["position"], C=c["C"], k=k)
            t_, h0, h_ = scores(Y[te, ki], S[te, ki]), scores(Y[ho_old, ki], S[ho_old, ki]), scores(Y[ho, ki], S[ho, ki])
            h_ref = c.get("heldout_auroc_97", c["heldout_auroc"])                                      # a rerun compares with the first run
            assert abs(t_[0] - c["test_auroc"]) < a.tol and abs(h0[0] - h_ref) < a.tol, (model, k, t_, h0, c)
            if abs(t_[0] - c["test_auroc"]) >= 2e-3 or abs(h0[0] - h_ref) >= 2e-3:
                c.update(saved_test_auroc=c["test_auroc"], saved_heldout_auroc=c["heldout_auroc"], test_auroc=t_[0], test_auprc=t_[1])
            print(f"{model} k={k}: test {t_[0]:.3f} (saved {c['test_auroc']:.3f})  L2 old {h0[0]:.3f} (saved {c['heldout_auroc']:.3f})  L2 topped up {h_[0]:.3f}", flush=True)
            c.update(heldout_auroc=h_[0], heldout_auprc=h_[1], heldout_pos_rate=float(Y[ho, ki].mean()), heldout_auroc_97=h0[0])
        save(model, rows, ev, Y, S)
        json.dump(res, open(OUT / f"{model}.json", "w"), indent=1)

    if a.skip_baselines: return
    from baselines import features
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    prox = np.concatenate([np.load(a.proximity), np.load(a.proximity_topup)])
    tmp = pathlib.Path(a.raw).parent / "proximity_all.npy"; np.save(tmp, prox)
    F = features(rows, a.raw, tmp)
    base = json.load(open(OUT / "baselines.json"))
    for name, X in F.items():
        S = np.full((len(rows), len(HORIZONS)), np.nan, np.float32)
        for ki, k in enumerate(HORIZONS):
            c = base[f"{name}_k{k}"]; y = Y[:, ki]
            sc = StandardScaler().fit(X[trva])
            m = LogisticRegression(C=c["C"], class_weight="balanced", max_iter=2000).fit(sc.transform(X[trva]), y[trva])
            S[ev, ki] = m.decision_function(sc.transform(X[ev]))
            t_, h0, h_ = scores(y[te], S[te, ki]), scores(y[ho_old], S[ho_old, ki]), scores(y[ho], S[ho, ki])
            assert abs(t_[0] - c["test_auroc"]) < 2e-3 and abs(h0[0] - c["heldout_auroc"]) < 2e-3, (name, k, t_, h0, c)
            print(f"{name} k={k}: test {t_[0]:.3f}  L2 old {h0[0]:.3f}  L2 topped up {h_[0]:.3f}", flush=True)
            c.update(heldout_auroc=h_[0], heldout_auprc=h_[1], heldout_auroc_97=h0[0])
        save(f"baseline_{name}", rows, ev, Y, S)
    json.dump(base, open(OUT / "baselines.json", "w"), indent=1)


if __name__ == "__main__":
    main()
