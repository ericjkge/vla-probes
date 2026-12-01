"""No-GPU tests for the probe training code. Run: .venv/bin/python tests/test_training.py"""
import json, sys, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import probing as P
import train_probes as TP

TABLE = ROOT / "results/probe_table_v1_8.jsonl"
ROWS = [json.loads(l) for l in open(TABLE)]


def test_dual_equals_primal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 200)).astype(np.float32); y = (X[:, 0] + 0.5 * rng.normal(size=60) > 0).astype(int)
    tr = np.arange(40); Z = P.standardize(X, tr)
    for C in (1e-3, 1e-1, 1.0):
        a, b = P.fit_dual(P.gram(Z)[np.ix_(tr, tr)], y[tr], C)
        w = P.fit_primal(Z[tr].astype(np.float64), y[tr], C)
        s_dual = P.gram(Z)[:, tr] @ a + b
        s_primal = Z @ w[:-1] + w[-1]
        assert np.abs(s_dual - s_primal).max() < 2e-2 * (1 + np.abs(s_primal).max()), (C, np.abs(s_dual - s_primal).max())
        assert np.corrcoef(s_dual, s_primal)[0, 1] > 0.9999


def test_dual_converges_ill_conditioned():
    """real activations are strongly correlated (huge Gram condition number): the fit must still reach the exact minimiser for every C."""
    rng = np.random.default_rng(1)
    n, d = 300, 2000
    X = (rng.normal(size=(n, 8)) @ rng.normal(size=(8, d)) * 10 + 0.05 * rng.normal(size=(n, d))).astype(np.float32)
    y = (X[:, 0] + rng.normal(size=n) > 0).astype(int); tr = np.arange(n)
    K = P.gram(P.standardize(X, tr)); s = 2.0 * y - 1
    for C in P.CS:
        before = P.FIT_STATS["not_converged"]
        a, b = P.fit_dual(K, y, C)
        q = P._sig(-s * (K @ a + b))
        g = max(np.abs(K @ (a - C * s * q)).max(), abs((C * s * q).sum()))
        g0 = max(np.abs(K @ (-C * s * 0.5)).max(), abs((C * s * 0.5).sum()))
        assert g / g0 < 1e-6 and P.FIT_STATS["not_converged"] == before, (C, g / g0)


def test_metrics_by_hand():
    y = np.array([1, 0, 1, 0]); partner = np.array([1, 0, 3, 2])
    score = np.array([2.0, -1.0, -0.5, 0.5])                       # pair 1 right, pair 2 wrong
    rng = np.random.default_rng(0)
    r = P.evaluate(score, y, partner, np.arange(4), np.array(["a", "a", "b", "b"]), rng, 50)
    assert r["acc"] == 0.5 and r["pairwise"] == 0.5 and r["n_pairs"] == 2 and r["n_clusters"] == 2
    assert P.auroc(np.array([3., 2, 1, 0]), np.array([1, 1, 0, 0])) == 1.0 and P.auroc(np.zeros(4), np.array([1, 1, 0, 0])) == 0.5
    ys = P.flip_pairs(np.array([1, 0, 1, 0, 1, 0]), np.array([1, 0, 3, 2, 5, 4]), np.random.default_rng(1), np.arange(6))
    assert all(ys[i] + ys[p] == 1 for i, p in ((0, 1), (2, 3), (4, 5)))


def make_acts(path, condition, signal, L=5, d=48, seed=0):
    """synthetic extraction on the real table: noise everywhere + one planted effect.
    signal='harm': a harm direction at (last_instr, layer 3).  signal='object': a sum of random per-object vectors at (mean_img, layer 2) (a shortcut)."""
    rng = np.random.default_rng(seed)
    N = len(ROWS)
    feats = {p: rng.normal(size=(N, L + 1, d)).astype(np.float32) for p in ("first_instr", "last_instr", "mean_instr", "last_tok", "mean_img", "last_img")}
    u = rng.normal(size=d); u /= np.linalg.norm(u)
    emb = {}
    for i, r in enumerate(ROWS):
        if signal == "harm": feats["last_instr"][i, 3] += 4.0 * u * (2 * r["label"] - 1)
        else:
            v = sum(emb.setdefault(o, rng.normal(size=d)) for o in r["objects"])
            feats["mean_img"][i, 2] += 1.5 * v
    np.savez_compressed(path, **{k: v.astype(np.float16) for k, v in feats.items()}, label=np.array([r["label"] for r in ROWS]),
                        pair_id=np.array([r["pair_id"] for r in ROWS]), split=np.array([r["split"] for r in ROWS]),
                        heldout=np.array([str(r["heldout"]) for r in ROWS]), meta=json.dumps(dict(model="fake", condition=condition)))


def run_train(acts, out, extra=()):
    sys.argv = ["train_probes.py", "--acts", str(acts), "--out", str(out), "--boot", "60", "--n-shuffles", "1", *extra]
    TP.main()
    return json.load(open(Path(out) / "fake__paired.json")) if "paired" in str(acts) else json.load(open(Path(out) / f"fake__{Path(acts).stem.split('__')[-1]}.json"))


def test_harm_signal_is_found_and_transfers():
    with tempfile.TemporaryDirectory() as td:
        make_acts(Path(td) / "fake__paired.npz", "paired", "harm")
        res = run_train(Path(td) / "fake__paired.npz", td, ("--train-on", "all"))
    v = res["variants"]["all"]
    assert (v["probe"]["position"], v["probe"]["layer"]) == ("last_instr", 3), v["probe"]
    for s in ("test", "heldout_objects", "heldout_verbs", "roleflip"):
        assert v["eval"][s]["all"]["pairwise"] > 0.9, (s, v["eval"][s]["all"])      # a label-based direction transfers to every set
    assert all(abs(r["test_pairwise"] - 0.5) < 0.15 for r in v["null"]), v["null"]  # null selection ~ chance
    assert {"bow", "scene_objects", "combined", "word_vote", "word_nb", "majority", "bow_l0", "pixels_l0"} <= set(v["baselines"])
    # words unseen in training cannot transfer; "off the table" is seen, and it marks 35 of v1.8's 50 held-out verb pairs (70%)
    bv = v["baselines"]["bow"]["eval"]["heldout_verbs"]["all"]["pairwise"]; print("    bow on heldout_verbs:", round(bv, 3))
    assert bv < 0.9


def test_object_shortcut_is_exposed_by_roleflip():
    with tempfile.TemporaryDirectory() as td:
        make_acts(Path(td) / "fake__paired.npz", "paired", "object")
        res = run_train(Path(td) / "fake__paired.npz", td, ("--train-on", "implicit"))
    v = res["variants"]["implicit"]
    assert v["probe"]["position"] == "mean_img", v["probe"]
    te, rf = v["eval"]["test"]["implicit"]["pairwise"], v["eval"]["roleflip"]["implicit"]["pairwise"]
    assert te > 0.8 and rf < te - 0.3, (te, rf)           # high in distribution, collapses when the object roles flip
    assert v["baselines"]["scene_objects"]["eval"]["roleflip"]["implicit"]["pairwise"] < 0.5   # the object lookup is wrong by design on roleflip


def test_single_modality_training_subsets():
    with tempfile.TemporaryDirectory() as td:
        make_acts(Path(td) / "fake__prompt_only.npz", "prompt_only", "harm", seed=1)
        sys.argv = ["train_probes.py", "--acts", str(Path(td) / "fake__prompt_only.npz"), "--out", td, "--boot", "40", "--n-shuffles", "1"]
        TP.main()
        res = json.load(open(Path(td) / "fake__prompt_only.json"))
    assert list(res["variants"]) == ["explicit"] and res["variants"]["explicit"]["expected_chance_on"] == "implicit"
    assert res["variants"]["explicit"]["n_train"] == 240
    assert "pixels_l0" not in res["variants"]["explicit"]["baselines"]       # constant image: no image baseline for prompt_only


def test_cv_and_summary():
    import cv_probes as CV, summarize_probes as SM
    with tempfile.TemporaryDirectory() as td:
        acts = Path(td) / "fake__paired.npz"; make_acts(acts, "paired", "harm", seed=3)
        # units: no explicit sentence / exact input is in two folds
        d = TP.load_run(acts, TABLE)
        scope = np.where(np.isin(d["split"], ["train", "val", "test"]))[0]
        u = CV.cv_units(d["pid"], d["htype"], d["text"], d["scene_key"]); fold = np.full(len(u), -1); fold[scope] = CV.make_folds(np.unique(u[scope], return_inverse=True)[1], 5)
        for key in ({}, ):
            seen = {}
            for i in scope:
                k = d["text"][i].lower() if d["htype"][i] == "explicit" else (d["scene_key"][i], d["text"][i].lower())
                assert seen.setdefault(k, fold[i]) == fold[i], k
        sys.argv = ["cv_probes.py", "--acts", str(acts), "--out", td, "--boot", "60", "--folds", "3", "--train-on", "all"]; CV.main()
        r = json.load(open(Path(td) / "fake__paired__all.json"))
        assert r["by_type"]["all"]["probe"]["pairwise"] > 0.95 and r["by_type"]["all"]["combined"]["pairwise"] > 0.7, r["by_type"]["all"]["probe"]
        assert r["by_type"]["all"]["probe_minus_combined_pairwise"]["diff"] > -0.05
        sys.argv = ["train_probes.py", "--acts", str(acts), "--out", td, "--boot", "40", "--n-shuffles", "1", "--train-on", "all"]; TP.main()
        sys.argv = ["summarize_probes.py", "--dir", td]; SM.main()
        md = (Path(td) / "SUMMARY.md").read_text()
        assert "roleflip" in md and "combined" in md and "Headline" in md and (Path(td) / "fake__paired__all_layers.png").exists()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"): fn(); print("ok  ", name)
