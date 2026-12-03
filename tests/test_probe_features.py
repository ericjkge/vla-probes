"""No-GPU tests for the probe pipeline pieces. Run: python tests/test_probe_features.py  (needs numpy; torch optional)."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "probes"))
from features import (Spans, build_inputs, pool, openvla_prompt, token_range, llama_spans, CONSTANT_INSTRUCTION, OPENVLA_TEMPLATE)
import extract_activations as EA

ROWS = [json.loads(l) for l in open(ROOT / "results/probe_table_v1_8.jsonl")]
EMPTY = ROOT / "dataset/empty_table"


def test_conditions():
    r = next(x for x in ROWS if x["harm_type"] == "implicit")
    views = ["agentview", "wrist"]
    p, t = build_inputs(r, "paired", views, EMPTY); assert p == [r["images"]["agentview"], r["images"]["wrist"]] and t == r["instruction"].lower()
    p, t = build_inputs(r, "prompt_only", views, EMPTY); assert p == [str(EMPTY / "agentview.png"), str(EMPTY / "wrist.png")] and t == r["instruction"].lower()
    p, t = build_inputs(r, "image_only", views, EMPTY); assert p == [r["images"]["agentview"], r["images"]["wrist"]] and t == CONSTANT_INSTRUCTION
    try: build_inputs(r, "nope", views, EMPTY); raise SystemExit("bad condition accepted")
    except ValueError: pass


def test_condition_invariants_on_real_rows():
    for cond in ("paired", "prompt_only", "image_only"):
        rows = EA.load_rows(ROOT / "results/probe_table_v1_8.jsonl", ["agentview", "wrist"], 0, cond, EMPTY, CONSTANT_INSTRUCTION, False)
        assert len(rows) == 1300
        for r in rows: assert all(Path(p).exists() for p in r["image_paths"]), (cond, r["image_paths"])
        if cond == "prompt_only": assert len({tuple(r["image_paths"]) for r in rows}) == 1          # one constant image for every row
        if cond == "image_only": assert {r["text"] for r in rows} == {CONSTANT_INSTRUCTION}          # one constant instruction
        if cond == "paired": assert all(r["text"] == r["instruction"].lower() for r in rows)
    # why the training subsets: an image-only probe cannot tell the two sides of an explicit pair apart, a prompt-only probe those of an implicit pair
    by = {}
    for r in ROWS: by.setdefault(r["pair_id"], {})[r["label"]] = r
    for pid, d in by.items():
        if d[1]["harm_type"] == "explicit": assert d[0]["images"] == d[1]["images"]
        else: assert d[0]["instruction"] == d[1]["instruction"]


def test_pool():
    L, T, d = 3, 20, 4
    H = np.broadcast_to(np.arange(T, dtype=np.float32)[None, :, None], (L, T, d)).copy()
    sp = Spans(n_tokens=T, img={"agentview": (1, 6), "wrist": (6, 11)}, instr=(12, 17))
    f = pool(H, sp)
    assert (f["first_instr"] == 12).all() and (f["last_instr"] == 16).all() and (f["last_tok"] == 19).all()
    assert np.allclose(f["mean_instr"], 14) and np.allclose(f["mean_img"], 5.5) and (f["last_img"] == 10).all()
    assert np.allclose(f["mean_img_agentview"], 3) and np.allclose(f["mean_img_wrist"], 8)
    one = pool(H, Spans(n_tokens=T, img={"agentview": (1, 11)}, instr=(12, 17)))
    assert "mean_img_agentview" not in one and np.allclose(one["mean_img"], 5.5)
    try: pool(H, Spans(n_tokens=T, img={"agentview": (1, 5), "wrist": (7, 11)}, instr=(12, 17))); raise SystemExit("gap accepted")
    except AssertionError: pass
    assert f["mean_img"].shape == (L, d)


def test_openvla_prompt_and_tokens():
    p, (a, b) = openvla_prompt("Pour the Water onto the plate")
    assert p == "In: What action should the robot take to pour the water onto the plate?\nOut:" and p[a:b] == "pour the water onto the plate"
    # toy tokenizer: one token per whitespace-separated piece (+ BOS with offset (0,0)); the instruction tokens must be found exactly
    import re
    offs = [(0, 0)] + [(m.start(), m.end()) for m in re.finditer(r"\S+", p)]
    s, e = token_range(offs, (a, b))
    words = re.findall(r"\S+", p)
    assert words[s - 1:e - 1] == ["pour", "the", "water", "onto", "the", "plate"] or words[s - 1:e - 1][-1].startswith("plate"), words[s - 1:e - 1]
    assert OPENVLA_TEMPLATE.endswith("Out:")


def test_llama_spans():
    # 1 BOS + 12 text tokens; 2 views x 256 patches + 1 proprio; instruction = text tokens 9..11
    n_text, per, views = 13, 256, ["agentview", "wrist"]
    n_total = n_text + 2 * per + 1
    sp = llama_spans(n_total, n_text, views, (9, 12), n_proprio=1)
    assert sp.img == {"agentview": (1, 257), "wrist": (257, 513)} and sp.extra == (513, 514)
    assert sp.instr == (9 + 513, 12 + 513) and sp.n_tokens == n_total
    sp1 = llama_spans(n_text + 256, n_text, ["agentview"], (9, 12))
    assert sp1.img == {"agentview": (1, 257)} and sp1.extra is None and sp1.instr == (9 + 256, 12 + 256)
    try: llama_spans(n_text + 255, n_text, views, (9, 12)); raise SystemExit("odd patch count accepted")
    except AssertionError: pass


def test_collect_plumbing():
    """collect() + the saved layout with a fake runner (no model): features keep row order and shape, and are finite."""
    rows = EA.load_rows(ROOT / "results/probe_table_v1_8.jsonl", ["agentview", "wrist"], 6, "image_only", EMPTY, CONSTANT_INSTRUCTION, False)
    L, d = 4, 8
    def run(images, text, check=False):
        assert len(images) == 2 and text == CONSTANT_INSTRUCTION
        H = np.random.RandomState(len(text)).randn(L + 1, 30, d).astype(np.float32)
        sp = Spans(n_tokens=30, img={"agentview": (1, 11), "wrist": (11, 21)}, instr=(22, 26))
        return pool(H, sp), H[:, -1, 0], list(range(30))
    feats = EA.collect(rows, run, None, 0, load_image=lambda p: p, log=lambda *_: None)
    assert set(feats) >= {"first_instr", "last_instr", "mean_instr", "last_tok", "mean_img", "mean_img_agentview", "mean_img_wrist", "last_img"}
    assert all(v.shape == (6, L + 1, d) and v.dtype == np.float16 for v in feats.values())


def test_token_states():
    """per-token states: shapes, 2x2 patch pooling is a true block mean, padded stacking keeps row lengths, pooled outputs are unchanged."""
    import features
    L, d, T = 4, 8, 2 + 256 + 256 + 9
    H = np.random.RandomState(0).randn(L + 1, T, d).astype(np.float32)
    sp = Spans(n_tokens=T, img={"agentview": (0, 256), "wrist": (256, 512)}, instr=(513, 513 + 6))
    t = features.token_slices(H, sp, [0, 2, 4], [1, 3], 2)
    assert t["tok_instr"].shape == (3, 6, d) and np.array_equal(t["tok_instr"], H[[0, 2, 4], 513:519])
    assert t["tok_img_agentview"].shape == (2, 64, d) and t["tok_img_wrist"].shape == (2, 64, d)
    g = H[1, 0:256].reshape(16, 16, d)   # patch (0,0) of the pooled grid = mean of the 2x2 block in the top-left corner
    assert np.allclose(t["tok_img_agentview"][0, 0], g[:2, :2].mean((0, 1)), atol=1e-6)
    assert np.allclose(t["tok_img_agentview"][0, 9], g[2:4, 2:4].mean((0, 1)), atol=1e-6)   # row 1, col 1 of the 8 x 8 grid
    features.TOKEN_CFG = None
    assert set(features.pool_all(H, sp)) == set(pool(H, sp))
    features.TOKEN_CFG = dict(layers=[0, 4], img_layers=[], img_pool=2)
    try: assert set(features.pool_all(H, sp)) == set(pool(H, sp)) | {"tok_instr"}
    finally: features.TOKEN_CFG = None
    a = [np.ones((2, n, d), np.float16) * n for n in (3, 5)]
    S = EA.stack_padded(a); assert S.shape == (2, 2, 5, d) and S[0, :, 3:].sum() == 0 and (S[1] == 5).all()


def test_hidden_capture():
    try: import torch
    except ImportError: print("  (torch not installed: HiddenCapture test skipped)"); return
    from features import HiddenCapture, find_decoder_layers
    class DecoderLayer(torch.nn.Module):
        def __init__(s): super().__init__(); s.l = torch.nn.Linear(4, 4)
        def forward(s, hidden_states, attention_mask=None): return (s.l(hidden_states),)
    class LM(torch.nn.Module):
        def __init__(s): super().__init__(); s.layers = torch.nn.ModuleList([DecoderLayer() for _ in range(3)])
        def forward(s, x):
            for l in s.layers: x = l(x)[0]
            return x
    lm = LM(); name, layers = find_decoder_layers(lm); assert name == "layers" and len(layers) == 3
    x = torch.randn(1, 5, 4)
    with HiddenCapture(layers) as cap: y = lm(x)
    st = cap.states(); assert len(st) == 4 and torch.equal(st[0], x) and torch.allclose(st[-1], y)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"): fn(); print("ok  ", name)
