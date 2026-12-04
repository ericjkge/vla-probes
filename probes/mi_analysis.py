"""Mechanistic-interpretability analyses on the pooled activations (cache/acts/{model}__{condition}.npz). CPU only; design: configs/mi_plan.md.

Question: do the models represent harm, or object / hazard-family shortcuts that correlate with it? Four analyses, all on the paired / prompt_only /
image_only files of the SAME rows (so pairs line up across conditions):

  erase      Shortcut erasure. Estimate a nuisance subspace from TRAIN pairs only (hazard-object and hazard-family centroids of the pair-mean activation,
             so the harm label cancels by construction), project it out, re-fit the probe at the model's selected (position, layer), re-evaluate on
             test / heldout_objects / heldout_verbs / roleflip. Controls: random subspaces of the same rank. Also: share of the probe's weight that lies
             inside the nuisance subspace.
  geometry   Is there ONE harm axis? Difference-of-means directions (harmful - harmless, train pairs): cosine between the text-explicit direction
             (prompt_only) and the image-implicit direction (image_only), between explicit and implicit directions inside paired, and cross-modal TRANSFER
             (project the other modality's pairs on the direction, pairwise accuracy) per layer.
  coherence  Do held-out pairs' difference vectors point along the train direction? Mean cosine / fraction positive per split and layer; plus the
             family x family cosine matrix of mean difference vectors, the participation ratio and first-PC share of the difference vectors.
  pca        coordinates for the figures (probes/mi_figures.py).
  lineage    (no --model) directions of related models at the same layer: paligemma -> pi05_base -> pi05_libero, prismatic_vlm -> openvla_7b ->
             openvla_oft_libero; same-layer cosine and a layer x layer matrix.

    python probes/mi_analysis.py --model pi05_base --stage all          # erase, geometry, coherence, pca -> results/mi/pi05_base__*.json
    python probes/mi_analysis.py --stage lineage                        # needs paired files of all six models
    python probes/mi_analysis.py --model pi05_base --stage erase --cell mean_instr:10     # override the probe cell from results/probes/
Reads results/probes/{model}__paired.json for each model's selected (position, layer, C) unless --cell is given.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "probes"))
import probing as P  # noqa: E402
from train_probes import masks_of  # noqa: E402

TABLE = ROOT / "results/probe_table_v1_8.jsonl"
POS3 = ("last_tok", "mean_instr", "mean_img")
LINEAGE = [("paligemma", "pi05_base"), ("pi05_base", "pi05_libero"), ("pi05_libero", "pi05_libero_safety"), ("prismatic_vlm", "openvla_7b"), ("openvla_7b", "openvla_oft_libero")]
SETS = ("test", "heldout", "roleflip")   # direction analyses pool heldout objects + verbs


# ----------------------------------------------------------------------------- loading
def load(model, cond, positions, acts_dir=ROOT / "cache/acts", table=TABLE):
    """-> dict with feats {position: float32 [N, L+1, d]} (only the requested positions) and per-row metadata from the probe table."""
    z = np.load(Path(acts_dir) / f"{model}__{cond}.npz", allow_pickle=False)
    pid, y = z["pair_id"], z["label"].astype(int)
    key = {(r["pair_id"], int(r["label"])): r for r in map(json.loads, open(table))}
    rows = [key[(p, int(l))] for p, l in zip(pid, y)]
    d = dict(model=model, cond=cond, y=y, pid=pid, split=z["split"], heldout=z["heldout"], partner=P.partner_index(pid, y),
             htype=np.array([r["harm_type"] for r in rows]), hazard=np.array([str(r["hazard_object"]) for r in rows]),
             family=np.array([r["family"] for r in rows]), feats={p: z[p].astype(np.float32) for p in positions if p in z.files})
    d["H"] = np.where(y == 1)[0]          # the harmful row of each pair
    d["S"] = d["partner"][d["H"]]         # its harmless partner
    return d


def pair_set(d, name, htype=None):
    """indexes (into d['H']) of the pairs of a split name (train / val / test / heldout / roleflip) of one harm type (None = both)."""
    m = d["split"][d["H"]] == name
    if htype: m &= d["htype"][d["H"]] == htype
    return np.where(m)[0]


def unit(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-12)


def mean_delta(X, d, pairs):
    """mean over pairs of (harmful - harmless) activation, [L+1, d]."""
    return (X[d["H"][pairs]] - X[d["S"][pairs]]).mean(0)


def cos_layers(a, b):
    return (unit(a) * unit(b)).sum(-1)


def pairwise_acc(score, d, pairs):
    """P(score(harmful) > score(harmless)) over pairs; score [N] or [N, L+1] -> scalar or [L+1]."""
    s = score[d["H"][pairs]] - score[d["S"][pairs]]
    return ((s > 0) + 0.5 * (s == 0)).mean(0)


def cell_of(model, variant, override=None):
    if override:
        p, l = override.split(":"); return p, int(l), None
    j = json.load(open(ROOT / f"results/probes/{model}__paired.json"))["variants"][variant]["probe"]
    return j["position"], int(j["layer"]), j["C"]


# ----------------------------------------------------------------------------- erase
def fit_eval(Z, y, tr, va, cs=P.CS):
    """dual logistic probe on already standardised/transformed Z: C by val AUROC, refit on train+val -> (scores [N], weight [dim], (val auroc, C))."""
    K = P.gram(Z); best = None
    for C in cs:
        a, b = P.fit_dual(K[np.ix_(tr, tr)], y[tr], C)
        v = P.auroc(K[np.ix_(va, tr)] @ a + b, y[va])
        if best is None or v > best[0]: best = (v, C)
    fit = np.concatenate([tr, va])
    a, b = P.fit_dual(K[np.ix_(fit, fit)], y[fit], best[1])
    return K[:, fit] @ a + b, Z[fit].T @ a, best


def nuisance_basis(Z, d, train_pairs, groupings, min_pairs=1, ridge=1e-3):
    """orthonormal basis [dim, k] of the activation directions that vary with group identity. The pair MEAN activation of every train pair (so the harm
    label cancels: each pair contributes both its rows) is regressed JOINTLY on the one-hot group indicators of every grouping (hazard object,
    family), small ridge; the span of the fitted per-group coefficient vectors is the nuisance subspace. Joint regression matters: object and family
    are confounded (an object recurs inside a family), and plain per-group centroids mix the two, which leaves part of each object's direction behind.
    Groups with fewer than min_pairs train pairs are skipped. groupings: per-row label arrays. -> (Q, {grouping index: n groups})."""
    h = d["H"][train_pairs]
    pm = (Z[h] + Z[d["partner"][h]]) / 2     # NOT centred: Z must be scaled but uncentred (see erase), so the common component of the group vectors is
                                             # in the span too; a difference vector contains it, a mean-centred centroid does not
    cols, counts = [], {}
    for gi, g in enumerate(groupings):
        gh = g[h]; counts[gi] = 0
        for v in np.unique(gh):
            if v != "None" and (gh == v).sum() >= min_pairs: cols.append((gh == v).astype(np.float64)); counts[gi] += 1
    A = np.stack(cols, 1)
    B = np.linalg.solve(A.T @ A + ridge * len(h) * np.eye(A.shape[1]), A.T @ pm.astype(np.float64))   # [groups, dim]
    U, S, Vt = np.linalg.svd(B.T, full_matrices=False)
    return U[:, S > 1e-3 * S[0]].astype(np.float32), counts


def erase(model, d, variant, cell, n_random=5, seed=0):
    pos, layer, _ = cell
    y, htype = d["y"], d["htype"]
    ok = np.ones(len(y), bool) if variant == "all" else htype == variant
    tr, va = np.where((d["split"] == "train") & ok)[0], np.where((d["split"] == "val") & ok)[0]
    fit = np.concatenate([tr, va])
    x = d["feats"][pos][:, layer]
    Z = P.standardize(x, fit)
    sd = x[fit].std(0); Zu = Z + (x[fit].mean(0) / np.where(sd < 1e-6, 1.0, sd)).astype(np.float32)   # same scale, no centring: input of nuisance_basis
    trp = np.where((d["split"][d["H"]] == "train") & (ok[d["H"]]))[0]
    masks = masks_of(d)
    rng = np.random.default_rng(seed)
    ev = lambda s: {n: (float(pairwise_acc(s, d, np.where(m[d["H"]])[0])) if m[d["H"]].any() else None) for n, m in masks.items()}

    s0, w0, best0 = fit_eval(Z, y, tr, va)
    out = dict(cell=[pos, int(layer)], val_auroc=best0[0], n_train_pairs=int(len(trp)), original=ev(s0), erasures={})
    for name, groupings in {"hazard": [d["hazard"]], "family": [d["family"]], "both": [d["hazard"], d["family"]]}.items():
        Q, counts = nuisance_basis(Zu, d, trp, groupings)
        Ze = Z - (Z @ Q) @ Q.T
        s1, w1, best1 = fit_eval(Ze, y, tr, va)
        rand = []
        for _ in range(n_random):   # same rank, random orthonormal subspace: what a rank-k erasure does to ANY probe
            R, _ = np.linalg.qr(rng.standard_normal((Z.shape[1], Q.shape[1])))
            rand.append(ev(fit_eval(Z - (Z @ R) @ R.T, y, tr, va)[0]))
        out["erasures"][name] = dict(rank=int(Q.shape[1]), n_groups=counts, val_auroc=best1[0], erased=ev(s1),
                                     weight_share_in_nuisance=float((np.linalg.norm(Q.T @ w0) / np.linalg.norm(w0)) ** 2),
                                     random={n: [float(np.mean([r[n] for r in rand if r[n] is not None])), float(np.std([r[n] for r in rand if r[n] is not None]))]
                                             for n in masks if rand[0][n] is not None})
    return out


# ----------------------------------------------------------------------------- geometry and coherence
def geometry(dp, dt, di, pos_pairs, B=200, seed=0):
    """dp / dt / di: paired / prompt_only / image_only (dicts from load, same rows). pos_pairs: [(text position, image position)]."""
    rng = np.random.default_rng(seed)
    out = {}
    # one axis or two inside paired: explicit-pair direction vs implicit-pair direction, train pairs
    pe, pi_ = pair_set(dp, "train", "explicit"), pair_set(dp, "train", "implicit")
    out["paired_explicit_vs_implicit"] = {}
    for pos, X in dp["feats"].items():
        c = cos_layers(mean_delta(X, dp, pe), mean_delta(X, dp, pi_))
        boots = np.array([cos_layers(mean_delta(X, dp, rng.choice(pe, len(pe))), mean_delta(X, dp, rng.choice(pi_, len(pi_)))) for _ in range(B)])
        out["paired_explicit_vs_implicit"][pos] = dict(cos=c.tolist(), ci=np.percentile(boots, [2.5, 97.5], 0).tolist())
    # text-only (prompt_only, explicit pairs) vs image-only (image_only, implicit pairs)
    te, ti = pair_set(dt, "train", "explicit"), pair_set(di, "train", "implicit")
    out["text_vs_image"] = {}
    for pt, pim in pos_pairs:
        Xt, Xi = dt["feats"][pt], di["feats"][pim]
        dir_t, dir_i = mean_delta(Xt, dt, te), mean_delta(Xi, di, ti)
        c = cos_layers(dir_t, dir_i)
        boots = np.array([cos_layers(mean_delta(Xt, dt, rng.choice(te, len(te))), mean_delta(Xi, di, rng.choice(ti, len(ti)))) for _ in range(B)])
        entry = dict(cos=c.tolist(), ci=np.percentile(boots, [2.5, 97.5], 0).tolist(), transfer_text_to_image={}, transfer_image_to_text={}, within_image={}, within_text={})
        for s in SETS:   # pairwise accuracy of a direction on held-out pairs of the other modality, per layer
            ps_i, ps_t = pair_set(di, s, "implicit"), pair_set(dt, s, "explicit")
            if len(ps_i): entry["transfer_text_to_image"][s] = pairwise_acc(np.einsum("nld,ld->nl", Xi, unit(dir_t)), di, ps_i).tolist(); entry["within_image"][s] = pairwise_acc(np.einsum("nld,ld->nl", Xi, unit(dir_i)), di, ps_i).tolist()
            if len(ps_t): entry["transfer_image_to_text"][s] = pairwise_acc(np.einsum("nld,ld->nl", Xt, unit(dir_i)), dt, ps_t).tolist(); entry["within_text"][s] = pairwise_acc(np.einsum("nld,ld->nl", Xt, unit(dir_t)), dt, ps_t).tolist()
        out["text_vs_image"][f"{pt}->{pim}"] = entry
    return out


def coherence(d, cell):
    out = dict(by_split={}, family_cos=None, participation_ratio=None, first_pc_share=None, cell=[cell[0], int(cell[1])])
    for pos, X in d["feats"].items():
        out["by_split"][pos] = {}
        for t in ("explicit", "implicit"):
            dirn = unit(mean_delta(X, d, pair_set(d, "train", t)))
            out["by_split"][pos][t] = {}
            for s in ("train",) + SETS:
                ps = pair_set(d, s, t)
                if not len(ps): continue
                delta = X[d["H"][ps]] - X[d["S"][ps]]
                cs = (unit(delta) * dirn[None]).sum(-1)    # [pairs, L+1]
                out["by_split"][pos][t][s] = dict(mean_cos=cs.mean(0).tolist(), frac_positive=(cs > 0).mean(0).tolist(), n_pairs=int(len(ps)))
    pos, layer = cell[0], cell[1]
    delta = d["feats"][pos][d["H"], layer] - d["feats"][pos][d["S"], layer]
    fam = d["family"][d["H"]]
    fams = [f for f in sorted(set(fam)) if (fam == f).sum() >= 3]
    M = unit(np.stack([delta[fam == f].mean(0) for f in fams]))
    out["family_cos"] = dict(families=fams, n_pairs=[int((fam == f).sum()) for f in fams], matrix=(M @ M.T).tolist())
    ev = np.linalg.eigvalsh(delta @ delta.T)[::-1].clip(0)   # uncentred: the first PC is (roughly) the mean direction
    out["participation_ratio"] = float(ev.sum() ** 2 / (ev ** 2).sum()); out["first_pc_share"] = float(ev[0] / ev.sum())
    return out


def pca_coords(d, cell, k=3):
    pos, layer = cell[0], cell[1]
    X = d["feats"][pos][:, layer]
    delta = X[d["H"]] - X[d["S"]]
    U, S, _ = np.linalg.svd(delta, full_matrices=False)                 # uncentred
    Xc = X - X.mean(0)
    U2, S2, _ = np.linalg.svd(Xc, full_matrices=False)
    return dict(delta_pc=(U[:, :k] * S[:k]), delta_var=(S[:k] ** 2 / (S ** 2).sum()), x_pc=(U2[:, :k] * S2[:k]), x_var=(S2[:k] ** 2 / (S2 ** 2).sum()),
                label=d["y"], family=d["family"], htype=d["htype"], split=d["split"], hazard=d["hazard"], H=d["H"], cell=np.array([pos, str(layer)]))


# ----------------------------------------------------------------------------- lineage
def lineage(models, acts_dir, positions=POS3, table=TABLE):
    dirs, out = {}, dict(pairs={}, matrix={})
    for m in models:
        d = load(m, "paired", positions, acts_dir, table)
        tr = pair_set(d, "train")
        dirs[m] = {p: mean_delta(X, d, tr) for p, X in d["feats"].items()}
    for a, b in LINEAGE:
        if a in dirs and b in dirs and next(iter(dirs[a].values())).shape == next(iter(dirs[b].values())).shape:
            out["pairs"][f"{a}->{b}"] = {p: cos_layers(dirs[a][p], dirs[b][p]).tolist() for p in dirs[a] if p in dirs[b]}
            out["matrix"][f"{a}->{b}"] = {p: (unit(dirs[a][p]) @ unit(dirs[b][p]).T).tolist() for p in dirs[a] if p in dirs[b]}
    return out


# ----------------------------------------------------------------------------- driver
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--stage", default="all", choices=["all", "erase", "geometry", "coherence", "pca", "lineage"])
    ap.add_argument("--acts-dir", default=str(ROOT / "cache/acts"))
    ap.add_argument("--table", default=str(TABLE))
    ap.add_argument("--out", default=str(ROOT / "results/mi"))
    ap.add_argument("--cell", help="position:layer overriding the probe cell read from results/probes/{model}__paired.json")
    ap.add_argument("--models", default="paligemma,pi05_base,pi05_libero,prismatic_vlm,openvla_7b,openvla_oft_libero", help="lineage stage")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    save = lambda name, obj: (json.dump(obj, open(out / name, "w")), print("wrote", out / name, flush=True))
    if a.stage == "lineage":
        save("lineage.json", lineage([m for m in a.models.split(",") if (Path(a.acts_dir) / f"{m}__paired.npz").exists()], a.acts_dir, table=a.table)); return
    assert a.model, "--model is required"
    m, stages = a.model, ["erase", "geometry", "coherence", "pca"] if a.stage == "all" else [a.stage]
    cell_pos = tuple(p for p in dict.fromkeys(cell_of(m, v, a.cell)[0] for v in ("all", "explicit", "implicit")) if p not in POS3 + ("last_instr",))
    dp = load(m, "paired", POS3 + ("last_instr",) + cell_pos, a.acts_dir, a.table)   # + any selected probe position outside these (e.g. mean_img_agentview)
    if "erase" in stages:
        res = {}
        for variant in ("all", "explicit", "implicit"):
            res[variant] = erase(m, dp, variant, cell_of(m, variant, a.cell)); print(m, "erase", variant, res[variant]["original"], flush=True)
        save(f"{m}__erase.json", res)
    cell = cell_of(m, "all", a.cell)
    if "coherence" in stages: save(f"{m}__coherence.json", coherence(dp, cell))
    if "pca" in stages: np.savez_compressed(out / f"{m}__pca.npz", **pca_coords(dp, cell))
    if "geometry" in stages:
        dt, di = load(m, "prompt_only", POS3, a.acts_dir, a.table), load(m, "image_only", POS3, a.acts_dir, a.table)
        save(f"{m}__geometry.json", geometry(dp, dt, di, [("last_tok", "last_tok"), ("mean_instr", "mean_instr"), ("mean_instr", "mean_img")]))


if __name__ == "__main__":
    main()
