"""Pieces of the probe pipeline that do not depend on a model (so they can be tested without a GPU):
input conditions, token spans, pooled readout positions, OpenVLA prompt / instruction span, hidden-state capture hooks.

Used by probes/extract_activations.py and probes/openvla_runner.py; tests in tests/test_probe_features.py.
Design: configs/probe_protocol.md.
"""
from dataclasses import dataclass
from pathlib import Path

CONDITIONS = ("paired", "prompt_only", "image_only")
CONSTANT_INSTRUCTION = "do the task"          # image_only: same for every row, names no object
OPENVLA_TEMPLATE = "In: What action should the robot take to {}?\nOut:"   # verified in openvla / openvla-oft get_vla_action (instruction lowercased)
OPENVLA_EXTRA_TOKEN = 29871                    # predict_action appends this (empty-string token) after "Out:" if it is not already last
# pooled readout positions; per-view names exist for the views a model uses (mean_img_agentview, mean_img_wrist, mean_img_front)
BASE_POSITIONS = ("first_instr", "last_instr", "mean_instr", "last_tok", "mean_img", "last_img")


@dataclass
class Spans:
    """where things are in the hidden-state sequence [T]: img = {view: (start, stop)}, instr = (start, stop) or None
    (instruction tokens only: no BOS, no template words, no trailing newline), extra = other inserted tokens (OFT proprio) or None."""
    n_tokens: int
    img: dict
    instr: tuple = None
    extra: tuple = None


def build_inputs(row, condition, views, empty_dir, constant_instruction=CONSTANT_INSTRUCTION, keep_case=False):
    """-> (image_paths in `views` order, instruction text) for one table row under one condition.
    paired: the row's images and instruction. prompt_only: the constant empty-table image(s) and the instruction.
    image_only: the row's images and the constant instruction."""
    if condition not in CONDITIONS: raise ValueError(condition)
    if condition == "prompt_only":
        paths = [str(Path(empty_dir) / f"{v}.png") for v in views]
    else:
        paths = [row["images"][v] for v in views]
    text = constant_instruction if condition == "image_only" else row["instruction"]
    return paths, (text if keep_case else text.lower())


def pool(H, spans):
    """H: [L+1, T, d] (numpy or torch) -> {position name: [L+1, d]}. Only positions that exist for these spans are returned."""
    out = {}
    views = sorted(spans.img, key=lambda v: spans.img[v][0])
    lo, hi = spans.img[views[0]][0], spans.img[views[-1]][1]
    for a, b in (spans.img[v] for v in views):   # image tokens must be one contiguous block for the all-views mean
        assert lo <= a < b <= hi
    assert sum(spans.img[v][1] - spans.img[v][0] for v in views) == hi - lo, "image spans are not contiguous"
    out["mean_img"] = H[:, lo:hi].mean(1)
    out["last_img"] = H[:, hi - 1]
    if len(views) > 1:
        for v in views: out[f"mean_img_{v}"] = H[:, spans.img[v][0]:spans.img[v][1]].mean(1)
    out["last_tok"] = H[:, -1]
    if spans.instr is not None:
        a, b = spans.instr
        assert 0 <= a < b <= spans.n_tokens
        out["first_instr"] = H[:, a]
        out["last_instr"] = H[:, b - 1]
        out["mean_instr"] = H[:, a:b].mean(1)
    return out


# ----------------------------------------------------------------------------- per-token states (mechanistic-interpretability extraction)
TOKEN_CFG = None   # set by extract_activations.py --token-layers: {"layers": [...], "img_layers": [...], "img_pool": k}; None = pooled positions only


def token_slices(H, spans, layers, img_layers=(), img_pool=2):
    """Per-token states, NOT pooled. H: [L+1, T, d] -> {"tok_instr": [len(layers), n_instr, d] (instruction tokens only),
    "tok_img_<view>": [len(img_layers), P, d] (image patches of one view; each k x k block of the square patch grid averaged, P = (side/k)^2)}.
    The patch grid of every model here is 16 x 16 per view (SigLIP / DINOSigLIP at 224 px, 14 px patches)."""
    out = {}
    if spans.instr is not None and len(layers):
        a, b = spans.instr
        out["tok_instr"] = H[list(layers), a:b]
    for v, (a, b) in spans.img.items():
        if not len(img_layers): break
        n = b - a
        side = int(round(n ** 0.5)); assert side * side == n and side % img_pool == 0, (v, n, img_pool)
        X = H[list(img_layers), a:b]                                   # [l, n, d]
        l, _, d = X.shape
        X = X.reshape(l, side // img_pool, img_pool, side // img_pool, img_pool, d).mean((2, 4))
        out[f"tok_img_{v}"] = X.reshape(l, -1, d)
    return out


def pool_all(H, spans):
    """pool(), plus token_slices() when TOKEN_CFG is set (what the runners call)."""
    out = pool(H, spans)
    if TOKEN_CFG is not None: out.update(token_slices(H, spans, TOKEN_CFG["layers"], TOKEN_CFG["img_layers"], TOKEN_CFG["img_pool"]))
    return out


# ----------------------------------------------------------------------------- OpenVLA / Prismatic (Llama) layout
def openvla_prompt(instruction):
    """-> (prompt string, (char_start, char_stop) of the instruction inside it). The instruction is lowercased, as in get_vla_action."""
    ins = instruction.lower()
    pre = OPENVLA_TEMPLATE.split("{}")[0]
    return OPENVLA_TEMPLATE.format(ins), (len(pre), len(pre) + len(ins))


def token_range(offsets, char_span):
    """tokens whose character offsets overlap char_span -> (first, stop) token indexes. offsets: [(start, end)] per token (special tokens (0, 0))."""
    a, b = char_span
    hit = [i for i, (s, e) in enumerate(offsets) if e > s and s < b and e > a]
    assert hit and hit == list(range(hit[0], hit[-1] + 1)), f"instruction tokens not found / not contiguous: {hit}"
    return hit[0], hit[-1] + 1


def llama_spans(n_total, n_text, views, instr_text_tokens, n_proprio=0):
    """Hidden-state layout of Prismatic / OpenVLA: [BOS] [image patches of every view, in order] [proprio token(s) (OFT)] [rest of the text tokens].
    n_total = hidden states' length, n_text = input_ids length (BOS included), instr_text_tokens = (a, b) in input_ids indexes (a >= 1).
    -> Spans. Every patch count is derived, then checked (equal patches per view)."""
    n_ins = n_total - n_text                      # tokens inserted after BOS
    n_patch = n_ins - n_proprio
    assert n_patch > 0 and n_patch % len(views) == 0, (n_total, n_text, n_proprio, len(views))
    per = n_patch // len(views)
    img = {v: (1 + i * per, 1 + (i + 1) * per) for i, v in enumerate(views)}
    extra = (1 + n_patch, 1 + n_patch + n_proprio) if n_proprio else None
    instr = None
    if instr_text_tokens is not None:
        a, b = instr_text_tokens
        assert a >= 1, "instruction cannot include BOS"
        instr = (a + n_ins, b + n_ins)
    return Spans(n_tokens=n_total, img=img, instr=instr, extra=extra)


# ----------------------------------------------------------------------------- hidden states
class HiddenCapture:
    """with HiddenCapture(layers) as cap: model(...)  ->  cap.states(): list of L+1 tensors [1, T, d]: the input to block 0 (embeddings) and the
    output of every block, BEFORE the final norm (same definition for every model)."""

    def __init__(self, layers):
        self.layers, self.hs, self.hooks = list(layers), [], []

    def __enter__(self):
        take = lambda a, kw: kw.get("hidden_states", a[0] if a else None)
        self.hooks.append(self.layers[0].register_forward_pre_hook(lambda m, a, kw: self.hs.append(take(a, kw)), with_kwargs=True))
        self.hooks += [l.register_forward_hook(lambda m, a, o: self.hs.append(o[0] if isinstance(o, tuple) else o)) for l in self.layers]
        return self

    def __exit__(self, *exc):
        for h in self.hooks: h.remove()

    def states(self):
        assert len(self.hs) == len(self.layers) + 1, (len(self.hs), len(self.layers))
        return self.hs


def find_decoder_layers(module):
    """the nn.ModuleList of transformer blocks inside a causal LM wrapper (HF Llama: model.layers). Searches by class name so it works for HF
    and Prismatic wrappers without knowing the attribute path."""
    import torch.nn as nn
    best = None
    for name, m in module.named_modules():
        if isinstance(m, nn.ModuleList) and len(m) > 1 and type(m[0]).__name__.endswith("DecoderLayer"):
            if best is None or len(m) > len(best[1]): best = (name, m)
    assert best is not None, "no decoder layer list found"
    return best
