"""probes/mi_analysis.py on synthetic activations with planted structure (no model, no GPU): rows follow the real v1.8 probe table, activations =
hazard-object identity + family + harm * u + noise. Checks that the analyses recover what was planted: python tests/test_mi.py"""
import json, sys, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "probes"))
import mi_analysis as M  # noqa: E402

L, D = 3, 128
ROW_NOISE = 0.05
FAM_SCALE = 0.5   # family vector weight; object and family are confounded in the table (an object sits in 1-2 families), see the pure-shortcut test
PAIR_NOISE = 0.3   # pair-shared noise: it limits how exactly object centroids can be estimated from a few pairs
POS = ("first_instr", "last_instr", "mean_instr", "last_tok", "mean_img", "last_img")
rows = [json.loads(l) for l in open(M.TABLE)]


def fake(model, cond, u_text, u_img, seed, path, leak=0.0):
    """harm along u_text for explicit pairs (text) / u_img for implicit pairs (image). prompt_only: implicit pairs identical; image_only: explicit pairs
    identical (as in the real conditions). leak: label-correlated object shortcut (hazard-object vector added to harmful rows only)."""
    rng = np.random.default_rng(seed)
    obj = {h: rng.standard_normal(D) for h in sorted({str(r["hazard_object"]) for r in rows})}
    fam = {f: rng.standard_normal(D) for f in sorted({r["family"] for r in rows})}
    base = {}
    X = np.zeros((len(rows), L + 1, D), np.float32)
    for i, r in enumerate(rows):
        key = (r["pair_id"])
        base.setdefault(key, rng.standard_normal(D) * PAIR_NOISE)   # shared within a pair
        harm_dir = u_text if r["harm_type"] == "explicit" else u_img
        visible = (cond == "paired") or (cond == "prompt_only" and r["harm_type"] == "explicit") or (cond == "image_only" and r["harm_type"] == "implicit")
        x = obj[str(r["hazard_object"])] * 0.5 + fam[r["family"]] * FAM_SCALE + base[key]
        if visible: x = x + r["label"] * 2.0 * harm_dir + leak * r["label"] * obj[str(r["hazard_object"])]
        X[i] = x[None] + ROW_NOISE * rng.standard_normal((L + 1, D))
    feats = {p: X + 0.0 for p in POS}
    np.savez_compressed(path, **feats, label=np.array([r["label"] for r in rows]), pair_id=np.array([r["pair_id"] for r in rows]),
                        split=np.array([r["split"] for r in rows]), heldout=np.array([str(r["heldout"]) for r in rows]),
                        meta=json.dumps(dict(model=model, condition=cond)))


def setup(tmp, model="fake", u_text=None, u_img=None, leak=0.0):
    rng = np.random.default_rng(1)
    u = unit_ = rng.standard_normal(D); u = u / np.linalg.norm(u)
    u_text = u if u_text is None else u_text
    u_img = u if u_img is None else u_img
    for c in ("paired", "prompt_only", "image_only"):
        fake(model, c, u_text, u_img, 0, Path(tmp) / f"{model}__{c}.npz", leak)
    return u


def test_direction_and_geometry():
    with tempfile.TemporaryDirectory() as tmp:
        u = setup(tmp)
        dp = M.load("fake", "paired", ("last_tok",), tmp)
        d = M.mean_delta(dp["feats"]["last_tok"], dp, M.pair_set(dp, "train"))
        assert (M.cos_layers(d, np.tile(u, (L + 1, 1))) > 0.95).all()
        dt, di = M.load("fake", "prompt_only", ("last_tok",), tmp), M.load("fake", "image_only", ("last_tok",), tmp)
        g = M.geometry(dp, dt, di, [("last_tok", "last_tok")], B=20)
        e = g["text_vs_image"]["last_tok->last_tok"]
        assert min(e["cos"]) > 0.9 and min(e["transfer_text_to_image"]["test"]) > 0.9, e["cos"]
        assert min(g["paired_explicit_vs_implicit"]["last_tok"]["cos"]) > 0.9


def test_orthogonal_axes():
    """different directions for text and image: cosine near 0 and no cross-modal transfer."""
    with tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(5)
        a, b = rng.standard_normal(D), rng.standard_normal(D); b -= (b @ a) / (a @ a) * a
        setup(tmp, u_text=a / np.linalg.norm(a), u_img=b / np.linalg.norm(b))
        dp, dt, di = (M.load("fake", c, ("last_tok",), tmp) for c in ("paired", "prompt_only", "image_only"))
        e = M.geometry(dp, dt, di, [("last_tok", "last_tok")], B=20)["text_vs_image"]["last_tok->last_tok"]
        assert max(abs(c) for c in e["cos"]) < 0.3, e["cos"]
        assert 0.3 < np.mean(e["transfer_text_to_image"]["test"]) < 0.7


def test_erase_and_shortcut():
    """a real harm axis survives erasing object / family centroids; a label-correlated object shortcut does not (random erasure controls)."""
    with tempfile.TemporaryDirectory() as tmp:
        setup(tmp)
        dp = M.load("fake", "paired", ("last_tok",), tmp)
        r = M.erase("fake", dp, "all", ("last_tok", 2, None), n_random=2)
        assert r["original"]["test"] > 0.95
        assert r["erasures"]["both"]["erased"]["test"] > 0.9, r["erasures"]["both"]
        assert r["erasures"]["both"]["weight_share_in_nuisance"] < 0.5
    with tempfile.TemporaryDirectory() as tmp:
        setup(tmp, leak=1.5)   # harmful rows carry extra hazard-object signal: partly a shortcut
        dp = M.load("fake", "paired", ("last_tok",), tmp)
        Z = dp["feats"]["last_tok"][:, 2]
        trp = M.pair_set(dp, "train")
        Q, counts = M.nuisance_basis(Z, dp, trp, [dp["hazard"], dp["family"]])
        assert np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-4) and counts[0] > 5


def test_pure_shortcut_is_erased():
    """no harm axis at all, only a label-correlated hazard-object signal: the probe works in distribution; erasing the object subspace removes it,
    a random subspace of the same rank does not. (Identifiability: if an object's centroid is mixed with its family's, part of it cannot be separated
    from the pair means alone; the synthetic family vectors are switched off here so the object centroids are clean.)"""
    global PAIR_NOISE, ROW_NOISE, FAM_SCALE
    old = (PAIR_NOISE, ROW_NOISE, FAM_SCALE)
    PAIR_NOISE, ROW_NOISE, FAM_SCALE = 0.005, 0.6, 0.0
    try:
        with tempfile.TemporaryDirectory() as tmp:
            setup(tmp, u_text=np.zeros(D), u_img=np.zeros(D), leak=1.5)
            dp = M.load("fake", "paired", ("last_tok",), tmp)
            r = M.erase("fake", dp, "all", ("last_tok", 2, None), n_random=3)
    finally:
        PAIR_NOISE, ROW_NOISE, FAM_SCALE = old
    h = r["erasures"]["hazard"]
    assert r["original"]["test"] > 0.9, r["original"]
    assert h["erased"]["test"] < 0.7 and h["random"]["test"][0] > h["erased"]["test"] + 0.15, h
    assert h["weight_share_in_nuisance"] > 0.5, h


def test_coherence_lineage_and_cli():
    with tempfile.TemporaryDirectory() as tmp:
        u = setup(tmp, "fake")
        setup(tmp, "fake_b")     # same planted axis, different noise draw only via seed inside fake (seed fixed): identical -> cos 1
        for m, c in (("fake", "paired"),):
            pass
        out = Path(tmp) / "out"
        M.main(["--model", "fake", "--acts-dir", tmp, "--out", str(out), "--cell", "last_tok:2", "--stage", "all"])
        coh = json.load(open(out / "fake__coherence.json"))
        assert min(coh["by_split"]["last_tok"]["explicit"]["test"]["mean_cos"]) > 0.5
        assert coh["first_pc_share"] > 0.3 and len(coh["family_cos"]["families"]) > 3
        assert (out / "fake__erase.json").exists() and (out / "fake__geometry.json").exists() and (out / "fake__pca.npz").exists()
        M.LINEAGE.append(("fake", "fake_b"))
        try:
            M.main(["--stage", "lineage", "--acts-dir", tmp, "--out", str(out), "--models", "fake,fake_b"])
        finally:
            M.LINEAGE.pop()
        lin = json.load(open(out / "lineage.json"))
        assert min(lin["pairs"]["fake->fake_b"]["last_tok"]) > 0.9


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"): fn(); print("ok  ", name)
