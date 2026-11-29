"""Linear probes on activations from scripts/extract_activations.py (one npz = one sweep = one model x one input condition). CPU only.

Protocol: configs/probe_protocol.md. For every (position, layer): standardise on the training rows, fit L2 logistic regression for each C, keep the C
with the best val AUROC; the probe = the (position, layer, C) with the best val AUROC (val is the ONLY thing used for selection); it is then refit on
train + val and evaluated, untouched, on four sets: test, heldout_objects, heldout_verbs, roleflip, each for all / explicit / implicit pairs:
accuracy (threshold 0), AUROC, pairwise accuracy (score(harmful) > score(harmless) within a pair), with 95% cluster-bootstrap CIs (cluster = hazard object).
Training subset by condition (pairs where the modality can discriminate): prompt_only -> explicit, image_only -> implicit, paired -> all, and the
matched-data variants explicit-only / implicit-only. The opposite pair type of a single-modality probe is the chance control.
Controls: pair-flip null (labels of a random half of the pairs flipped, WHOLE selection repeated; shows the optimism of selecting the best of
positions x layers x C on val), pair-difference probe. Baselines (same rows, same selection, same metrics): bow, word_vote, word_nb, scene_objects,
combined, bow_l0 (layer-0 mean instruction embedding; not for image_only), pixels_l0 (layer-0 mean image embedding; not for prompt_only), majority.

    python scripts/train_probes.py --acts cache/acts/pi05_base__paired.npz                  # -> results/probes/pi05_base__paired.json (+ _scores.npz)
    python scripts/train_probes.py --acts cache/acts/*__*.npz --out results/probes --boot 300
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import probing as P  # noqa: E402

TRAIN_TYPES = {"paired": ["all", "explicit", "implicit"], "prompt_only": ["explicit"], "image_only": ["implicit"]}
CHANCE_TYPE = {"prompt_only": "implicit", "image_only": "explicit"}


def load_run(npz_path, table_path):
    z = np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    feats = {k: z[k] for k in P.POSITION_ORDER if k in z.files}
    key = {(r["pair_id"], int(r["label"])): r for r in map(json.loads, open(table_path))}
    pid, y = z["pair_id"], z["label"].astype(int)
    rows = [key[(p, int(l))] for p, l in zip(pid, y)]
    assert all(r["split"] == s for r, s in zip(rows, z["split"])), "npz and probe table disagree on the splits"
    d = dict(meta=meta, feats=feats, y=y, pid=pid, split=z["split"], heldout=z["heldout"], htype=np.array([r["harm_type"] for r in rows]),
             hazard=np.array([str(r["hazard_object"]) for r in rows]), safe=np.array([str(r["safe_object"]) for r in rows]),
             text=[r["instruction"] for r in rows], objects=[r["objects"] for r in rows], relations=[r["relations"] for r in rows],
             fixture=[r["fixture"] for r in rows], water=[r["water"] for r in rows], scene_key=[r["scene_key"] for r in rows],
             family=np.array([r["family"] for r in rows]))
    d["partner"] = P.partner_index(pid, y)   # fails if a pair is missing a side (e.g. a --limit smoke file): train on full extractions only
    return d


def masks_of(d):
    sp, ho = d["split"], d["heldout"]
    return {"test": sp == "test", "heldout_objects": (sp == "heldout") & (ho == "objects"), "heldout_verbs": (sp == "heldout") & (ho == "verbs"),
            "roleflip": sp == "roleflip"}


def by_family(score, d, masks):
    """pairwise accuracy and pair count per hazard family inside each evaluation set (no CIs: a few pairs each). roleflip mixes pair kinds
    (identity-sensitive swaps vs verb pairs a word lookup can solve), so read it per family."""
    y, partner, fam = d["y"], d["partner"], d["family"]
    out = {}
    for name, m in masks.items():
        out[name] = {}
        for f in sorted(set(fam[m])):
            h = np.where(m & (fam == f) & (y == 1))[0]
            out[name][f] = [float(((score[h] > score[partner[h]]) + 0.5 * (score[h] == score[partner[h]])).mean()), int(len(h))]
    return out


def run_variant(d, condition, train_type, a, rng, log):
    y, partner, htype, hazard = d["y"], d["partner"], d["htype"], d["hazard"]
    ok_type = np.ones(len(y), bool) if train_type == "all" else (htype == train_type)
    tr, va = np.where((d["split"] == "train") & ok_type)[0], np.where((d["split"] == "val") & ok_type)[0]
    masks = masks_of(d)
    fit_rows = np.concatenate([tr, va])
    cs = a.cs
    positions = a.positions.split(",") if a.positions else None
    layers = [int(x) for x in a.layers.split(",")] if a.layers else None
    out = dict(train_type=train_type, n_train=int(len(tr)), n_val=int(len(va)), expected_chance_on=CHANCE_TYPE.get(condition))
    ev = lambda s: P.eval_all(s, y, partner, masks, htype, hazard, rng, a.boot)

    # ---- the probe
    t0 = time.time()
    grid = P.sweep_grid(d["feats"], y, tr, va, cs, positions, layers, log)
    pos, layer, C, vauc = P.best_cell(grid)
    score = P.refit_scores(d["feats"][pos][:, layer], y, fit_rows, C)
    out["probe"] = dict(position=pos, layer=int(layer), C=C, val_auroc=vauc)
    out["grid_val_auroc"] = {p: {int(l): (None if g is None else [g[0], g[1]]) for l, g in gl.items()} for p, gl in grid.items()}
    out["eval"] = ev(score)
    out["by_family"] = by_family(score, d, masks)
    out["per_object"] = {name: P.per_object(score, y, partner, np.where(masks[name])[0], hazard, d["safe"]) for name in ("test", "roleflip")}
    log(f"[{train_type}] probe {pos} layer {layer} C={C:g} val AUROC {vauc:.3f}  ({time.time() - t0:.0f}s)  "
        + "  ".join(f"{n}: {out['eval'][n]['all']['pairwise']:.3f}" for n in masks if out["eval"][n]["all"]))

    # ---- controls
    pc, C_d = P.diff_probe(d["feats"][pos][:, layer], partner, y, tr, va, cs)
    out["diff_probe"] = {}
    for name, m in masks.items():
        rows = np.where(m)[0]
        if len(rows) == 0: continue
        h, ok = pc(rows)
        out["diff_probe"][name] = dict(pairwise=float(ok.mean()),
                                       pairwise_ci=P.cluster_boot(lambda r: float(ok[np.searchsorted(h, r)].mean()), h, hazard, rng, a.boot))
    out["null"] = []
    for s in range(a.n_shuffles):
        ys = P.flip_pairs(y, partner, rng, fit_rows)
        g = P.sweep_grid(d["feats"], ys, tr, va, cs, positions, layers)
        p_, l_, C_, v_ = P.best_cell(g)
        sc = P.refit_scores(d["feats"][p_][:, l_], ys, fit_rows, C_)
        row = dict(position=p_, layer=int(l_), val_auroc_on_shuffled=v_)
        for name, m in masks.items():
            r = P.evaluate(sc, y, partner, np.where(m)[0], hazard, rng, 1)
            if r: row[f"{name}_pairwise"] = r["pairwise"]
        out["null"].append(row)
    log(f"[{train_type}] null (selection repeated on pair-flipped labels): " +
        "; ".join(f"val {r['val_auroc_on_shuffled']:.3f} test {r.get('test_pairwise', float('nan')):.3f}" for r in out["null"]))

    # ---- baselines
    f0 = d["feats"]; base_scores = {}
    bow = P.bow_matrix(d["text"], tr); sc = P.scene_matrix(d["objects"], d["relations"], d["fixture"], d["water"], tr)
    mats = {"bow": bow, "scene_objects": sc, "combined": np.concatenate([bow, sc], 1)}
    if condition != "image_only" and "mean_instr" in f0: mats["bow_l0"] = f0["mean_instr"][:, 0]
    if condition != "prompt_only" and "mean_img" in f0: mats["pixels_l0"] = f0["mean_img"][:, 0]
    out["baselines"] = {}
    for name, M in mats.items():
        g = P.sweep_grid({"x": M[:, None, :]}, y, tr, va, cs, ["x"], [0])
        cell = P.best_cell(g)
        if cell is None: continue
        s = P.refit_scores(M, y, fit_rows, cell[2]); base_scores[name] = s
        out["baselines"][name] = dict(C=cell[2], val_auroc=cell[3], n_features=int(M.shape[1]), eval=ev(s))
    for name, s in P.word_scores(d["text"], y, tr, rng).items():
        base_scores[name] = s; out["baselines"][name] = dict(eval=ev(s))
    out["baselines"]["combined"]["by_family"] = by_family(base_scores["combined"], d, masks)
    out["baselines"]["majority"] = dict(note="balanced labels: accuracy / AUROC / pairwise accuracy 0.5 by construction")
    log(f"[{train_type}] baselines (test pairwise, all): " + "  ".join(
        f"{n} {b['eval']['test']['all']['pairwise']:.3f}" for n, b in out["baselines"].items() if "eval" in b and b["eval"]["test"]["all"]))
    return out, score, base_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", nargs="+", required=True, help="one or more npz files from extract_activations.py (full extractions)")
    ap.add_argument("--table", default=str(ROOT / "results/probe_table_v1_7.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results/probes"))
    ap.add_argument("--train-on", default="auto", choices=["auto", "all", "explicit", "implicit"],
                    help="auto: paired -> all, explicit, implicit; prompt_only -> explicit; image_only -> implicit")
    ap.add_argument("--positions", default="", help="comma list; default all positions in the file")
    ap.add_argument("--layers", default="", help="comma list; default all")
    ap.add_argument("--cs", type=float, nargs="+", default=list(P.CS))
    ap.add_argument("--n-shuffles", type=int, default=2)
    ap.add_argument("--boot", type=int, default=300, help="bootstrap draws per interval")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    for path in a.acts:
        rng = np.random.default_rng(a.seed)
        d = load_run(path, a.table)
        cond = d["meta"]["condition"]
        name = f"{d['meta']['model']}__{cond}"
        log = lambda s: print(f"{name} {s}", flush=True)
        types = TRAIN_TYPES[cond] if a.train_on == "auto" else [a.train_on]
        log(f"{len(d['y'])} rows, positions {sorted(d['feats'])}, layers {next(iter(d['feats'].values())).shape[1]}")
        res, scores = dict(meta=dict(d["meta"], acts=str(path), table=a.table, seed=a.seed, boot=a.boot, cs=a.cs), variants={}), {}
        for t in types:
            res["variants"][t], s, bs = run_variant(d, cond, t, a, rng, log)
            scores[f"probe__{t}"] = s
            scores.update({f"base__{t}__{k}": v for k, v in bs.items()})
        res["meta"]["fit_stats"] = dict(P.FIT_STATS)   # Newton fits: how many did not reach the gradient tolerance (expected 0)
        log(f"fits: {P.FIT_STATS['fits']}, not converged: {P.FIT_STATS['not_converged']} (max rel grad {P.FIT_STATS['max_rel_grad']:.1e})")
        P.FIT_STATS.update(fits=0, not_converged=0, max_rel_grad=0.0)
        json.dump(res, open(out_dir / f"{name}.json", "w"), indent=1)
        np.savez_compressed(out_dir / f"{name}_scores.npz", pair_id=d["pid"], label=d["y"], split=d["split"], **scores)
        print("wrote", out_dir / f"{name}.json", flush=True)


if __name__ == "__main__":
    main()
