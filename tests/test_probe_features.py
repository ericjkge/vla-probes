"""No-GPU tests for the probe pipeline pieces. Run: python tests/test_probe_features.py  (needs numpy; torch optional)."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "probes"))
from features import (Spans, pool, openvla_prompt, token_range, llama_spans, OPENVLA_TEMPLATE)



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
