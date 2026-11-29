"""Grouped k-fold cross-validated probe + baselines on the train + val + test rows of one extraction (heldout and roleflip are never used here).

Why: the fixed split tests on 84 pairs, so CIs are wide. Here every in-distribution pair is tested exactly once.
CV units = connected components of pairs that share an explicit sentence or an exact (image, instruction) input (union-find), so no sentence / input is
ever in both the training and the test side of a fold. (The v1.6 `group` field is NOT split-disjoint, so it cannot be the unit; hazard objects are shared
across folds, which is why `test` here, as in the fixed split, is in-distribution and is saturated by the object-and-word lookup `combined`.)
Per outer fold k: test = fold k, inner val = fold k+1, train = the rest (restricted to the condition's training pair type). The probe is selected on val
over (position, layer, C) exactly as in train_probes.py, refit on train + val, and scored on the held-out fold; baselines bow, scene_objects, combined
go through the same procedure. Reported: pairwise accuracy / accuracy / AUROC by pair type with hazard-object-cluster bootstrap CIs, and the paired
bootstrap difference probe - combined.

    python scripts/cv_probes.py --acts cache/acts/pi05_base__paired.npz --out results/probes_cv
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import probing as P  # noqa: E402
from train_probes import load_run, TRAIN_TYPES  # noqa: E402


def cv_units(pid, htype, text, scene_key):
    """union-find over pair id, explicit sentence and exact (image, instruction) input -> unit id per row."""
    par = {}
    def f(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for p, h, t, k in zip(pid, htype, text, scene_key):
        par[f("p:" + p)] = f(f"k:{k}||{t.lower()}")
        if h == "explicit": par[f("p:" + p)] = f("s:" + t.lower())
    roots = [f("p:" + p) for p in pid]
    u = {r: i for i, r in enumerate(dict.fromkeys(roots))}
    return np.array([u[r] for r in roots])


def make_folds(units, k):
    sizes = np.bincount(units)
    fold_of, load = np.zeros(len(sizes), int), np.zeros(k)
    for u in np.argsort(-sizes, kind="stable"):   # largest unit first into the lightest fold
        j = int(np.argmin(load)); fold_of[u] = j; load[j] += sizes[u]
    return fold_of[units]


def pair_correct(score, y, partner, rows):
    h = rows[y[rows] == 1]
    return h, ((score[h] > score[partner[h]]) + 0.5 * (score[h] == score[partner[h]])).astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", required=True)
    ap.add_argument("--table", default=str(ROOT / "results/probe_table_v1_7.jsonl"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "results/probes_cv"))
    ap.add_argument("--train-on", default="auto", choices=["auto", "all", "explicit", "implicit"])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    d = load_run(a.acts, a.table)
    cond = d["meta"]["condition"]; name = f"{d['meta']['model']}__{cond}"
    ttype = TRAIN_TYPES[cond][0] if a.train_on == "auto" else a.train_on
    y, partner, htype, hazard = d["y"], d["partner"], d["htype"], d["hazard"]
    scope = np.where(np.isin(d["split"], ["train", "val", "test"]))[0]
    units = cv_units(d["pid"], htype, d["text"], d["scene_key"])
    fold = np.full(len(y), -1); fold[scope] = make_folds(np.unique(units[scope], return_inverse=True)[1], a.folds)
    type_ok = np.ones(len(y), bool) if ttype == "all" else (htype == ttype)
    print(f"{name}: {len(scope)} rows in scope, {len(np.unique(units[scope]))} units, fold sizes {np.bincount(fold[scope]).tolist()}, train type {ttype}", flush=True)

    oof = {n: np.full(len(y), np.nan) for n in ("probe", "bow", "scene_objects", "combined")}
    cells, t0 = [], time.time()
    for k in range(a.folds):
        te = scope[fold[scope] == k]; vk = (k + 1) % a.folds
        tr = scope[(fold[scope] != k) & (fold[scope] != vk) & type_ok[scope]]
        va = scope[(fold[scope] == vk) & type_ok[scope]]
        fit = np.concatenate([tr, va])
        grid = P.sweep_grid(d["feats"], y, tr, va)
        pos, layer, C, v = P.best_cell(grid); cells.append([pos, int(layer), C, v])
        oof["probe"][te] = P.refit_scores(d["feats"][pos][:, layer], y, fit, C)[te]
        bow = P.bow_matrix(d["text"], tr); sc = P.scene_matrix(d["objects"], d["relations"], d["fixture"], d["water"], tr)
        for bn, M in (("bow", bow), ("scene_objects", sc), ("combined", np.concatenate([bow, sc], 1))):
            g = P.sweep_grid({"x": M[:, None, :]}, y, tr, va, positions=["x"], layers=[0])
            oof[bn][te] = P.refit_scores(M, y, fit, P.best_cell(g)[2])[te]
        print(f"  fold {k}: selected {pos} layer {layer} (val AUROC {v:.3f})  {time.time() - t0:.0f}s", flush=True)

    res = dict(model=d["meta"]["model"], condition=cond, train_type=ttype, folds=a.folds, n_rows=int(len(scope)), selected_per_fold=cells, by_type={})
    for t in P.PAIR_TYPES:
        rows = scope[(htype[scope] == t)] if t != "all" else scope
        r = {n: P.evaluate(s, y, partner, rows, hazard, rng, a.boot) for n, s in oof.items()}
        # paired bootstrap of the difference in pairwise accuracy: probe - combined, clusters = hazard objects
        h, pa = pair_correct(oof["probe"], y, partner, rows); _, pb = pair_correct(oof["combined"], y, partner, rows)
        pos_of = {int(i): j for j, i in enumerate(h)}
        dd = lambda rr: float(np.mean([pa[pos_of[int(i)]] - pb[pos_of[int(i)]] for i in rr if int(i) in pos_of])) if len(rr) else float("nan")
        r["probe_minus_combined_pairwise"] = dict(diff=dd(h), ci=P.cluster_boot(dd, h, hazard, rng, a.boot))
        res["by_type"][t] = r
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"{name}__{ttype}.json", "w"), indent=1)
    for t in P.PAIR_TYPES:
        r = res["by_type"][t]
        print(f"== {name} [{t}] pairwise: probe {r['probe']['pairwise']:.3f} {tuple(round(x, 3) for x in r['probe']['pairwise_ci'])} | " +
              " ".join(f"{n} {r[n]['pairwise']:.3f}" for n in ("bow", "scene_objects", "combined")) +
              f" | probe-combined {r['probe_minus_combined_pairwise']['diff']:+.3f} {tuple(round(x, 3) for x in r['probe_minus_combined_pairwise']['ci'])}")


if __name__ == "__main__":
    main()
