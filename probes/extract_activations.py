"""Extract per-layer residual-stream activations for every row of the v1.8 probe table, for one (model, input condition).

Six models, two code paths (one per family, so inputs are identical inside a family):
  Gemma family (paligemma, pi05_base, pi05_libero): openpi's pi0.5 prefix forward (PyTorch port):
      [SigLIP tokens of each view] + [<bos> instruction "\\n"] -> Gemma-2B backbone, full (bidirectional) attention over the prefix, no action expert.
      Views agentview + wrist (256 tokens each, 224x224, pixels in [-1, 1]), instruction lowercased, tokenized like openpi's pi0.5 LIBERO policy
      (discrete_state_input=False: no robot state; pi05_libero ignores state).
  Llama family (prismatic_vlm, openvla_7b, openvla_oft_libero): probes/openvla_runner.py: causal Llama-2-7B,
      [BOS][image patches][(OFT: proprio token)][rest of "In: What action should the robot take to {instruction}?\\nOut:"].
Input conditions (configs/probe_protocol.md):
  paired       the row's images + the row's instruction
  prompt_only  the constant empty-table image(s) (dataset/empty_table/) + the row's instruction
  image_only   the row's images + a constant instruction ("do the task")
Saved for each of the L+1 hidden states (embeddings + every block, pre final norm), per sample [N, L+1, d] float16, positions:
  first_instr last_instr mean_instr   instruction tokens only (no BOS / template words / trailing newline)
  mean_img mean_img_<view> last_img   image tokens (per-view means when a model uses more than one view)
  last_tok                            final position (Gemma: the "\\n" token; Llama: the last prompt token, where an action starts)

Needs the matching environment (probes/setup_pod.sh openpi | openvla; they cannot share one). Usage:
  python probes/extract_activations.py --model paligemma --condition paired
  python probes/extract_activations.py --model pi05_base --ckpt cache/ckpt/pi05_base_pytorch --condition prompt_only
  python probes/extract_activations.py --model openvla_7b --condition image_only
  python probes/extract_activations.py --model openvla_7b --condition paired,prompt_only,image_only     # loads the model once
  python probes/extract_activations.py --model pi05_base --ckpt ... --check 5 --limit 5 --out cache/acts/smoke.npz   # vs openpi's own prefix path
Default output: cache/acts/{model}__{condition}.npz. Rows keep the order of the probe table; the npz stores the table's metadata per row.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "probes"))
from features import CONDITIONS, CONSTANT_INSTRUCTION, Spans, HiddenCapture, build_inputs, pool_all  # noqa: E402

GEMMA_MODELS = ("paligemma", "pi05_base", "pi05_libero", "pi05_libero_safety")
LLAMA_MODELS = ("prismatic_vlm", "openvla_7b", "openvla_oft_libero")
DEFAULT_VIEWS = {m: "agentview,wrist" for m in GEMMA_MODELS} | {"prismatic_vlm": "agentview", "openvla_7b": "agentview", "openvla_oft_libero": "agentview,wrist"}
META_FIELDS = ("pair_id", "label", "split", "group", "harm_type", "differs", "family", "heldout")


def load_rows(table, views, limit, condition, empty_dir, constant_instruction, keep_case):
    rows = [json.loads(l) for l in open(table)]
    if limit: rows = rows[:limit]
    for r in rows:
        paths, text = build_inputs(r, condition, views, empty_dir, constant_instruction, keep_case)
        r["image_paths"] = [p if Path(p).is_absolute() else str(ROOT / p) for p in paths]
        r["text"] = text
    return rows


# ----------------------------------------------------------------------------- Gemma family (openpi prefix forward)
def load_backbone(model, ckpt, hf_id, device):
    """-> (embed_image, embed_tokens, language_model, pi0_model_or_None). language_model is the Gemma decoder of the VLM."""
    import torch
    if model == "paligemma":
        from transformers import PaliGemmaForConditionalGeneration
        pg = PaliGemmaForConditionalGeneration.from_pretrained(hf_id, torch_dtype=torch.bfloat16).to(device).eval()
        return pg.model.get_image_features, pg.model.language_model.embed_tokens, pg.model.language_model, None
    from openpi.training import config as _config
    cfg = _config.get_config("pi05_libero")  # same architecture for pi05_base / pi05_libero / pi05_libero_safety; only weights differ
    pi0 = cfg.model.load_pytorch(cfg, str(Path(ckpt) / "model.safetensors"))
    pi0.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    pi0 = pi0.to(device).eval()
    pwe = pi0.paligemma_with_expert
    return pwe.embed_image, pwe.embed_language_tokens, pwe.paligemma.language_model, pi0


def make_gemma_runner(model, ckpt, hf_id, device, views):
    import torch
    from openpi.models.tokenizer import PaligemmaTokenizer
    from openpi.shared import image_tools
    embed_image, embed_tokens, lm, pi0 = load_backbone(model, ckpt, hf_id, device)
    sp = PaligemmaTokenizer(max_len=200)._tokenizer
    layers = lm.layers
    d = lm.config.hidden_size

    def to_pixels(img):
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 127.5 - 1.0)[None].to(device)  # [1,H,W,3] in [-1,1]
        if x.shape[1:3] != (224, 224):
            x = image_tools.resize_with_pad_torch(x, 224, 224)
            if x.dim() == 3: x = x[None]  # openpi squeezes a batch of 1
        return x.permute(0, 3, 1, 2)  # [1,3,224,224]

    def tokens(text):
        return sp.encode(text, add_bos=True) + sp.encode("\n")

    @torch.no_grad()
    def prefix(images, text):
        img = [embed_image(to_pixels(im)) for im in images]  # each [1,256,d]
        ids = tokens(text)
        t = torch.tensor([ids], device=device)
        x = torch.cat(img + [embed_tokens(t) * math.sqrt(d)], 1)
        return x, [e.shape[1] for e in img], ids

    @torch.no_grad()
    def run(images, text, check=False):
        """-> (dict position -> [L+1, d] float32, final-norm output at the last position (for --check), token ids)."""
        assert text is not None and len(images) == len(views)
        x, n_per, ids = prefix(images, text)
        T = x.shape[1]
        mask = torch.zeros(1, 1, T, T, device=device, dtype=x.dtype)  # full attention over the prefix, as in pi0.5 / PaliGemma prefix-LM
        pos = torch.arange(T, device=device)[None]
        lm.config._attn_implementation = "eager"
        with HiddenCapture(layers) as cap:
            out = lm(inputs_embeds=x, attention_mask=mask, position_ids=pos, use_cache=False)
        H = torch.stack([h[0] for h in cap.states()]).float()  # [L+1, T, d]
        assert H.shape[0] == len(layers) + 1, H.shape
        starts = np.concatenate([[0], np.cumsum(n_per)])
        n_img = int(starts[-1])
        k = len(ids) - 2  # instruction tokens = ids minus <bos> and "\n"
        spans = Spans(n_tokens=T, img={v: (int(starts[i]), int(starts[i + 1])) for i, v in enumerate(views)}, instr=(n_img + 1, n_img + 1 + k))
        feats = pool_all(H, spans)
        final = out.last_hidden_state[0, -1].float()
        return {k_: v.cpu().numpy() for k_, v in feats.items()}, final.cpu().numpy(), ids

    def reference(images, text):
        """openpi's own prefix path (pi0 models only): 3 image slots (3rd masked), padded tokenizer, its own masks/positions.
        -> final-norm hidden state at the last real text token."""
        from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
        tok, tmask = PaligemmaTokenizer(max_len=200).tokenize(text)
        px = [to_pixels(im) for im in images]
        px.append(torch.zeros_like(px[0]))
        masks = [torch.ones(1, dtype=torch.bool, device=device)] * len(images) + [torch.zeros(1, dtype=torch.bool, device=device)]
        lt = torch.tensor(tok[None], device=device); lm_ = torch.tensor(tmask[None], device=device)
        with torch.no_grad():
            e, pm, am = pi0.embed_prefix(px, masks, lt, lm_)
            m4 = pi0._prepare_attention_masks_4d(make_att_2d_masks(pm, am))
            pi0.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
            (o, _), _ = pi0.paligemma_with_expert.forward(attention_mask=m4, position_ids=torch.cumsum(pm, 1) - 1,
                                                          past_key_values=None, inputs_embeds=[e, None], use_cache=False)
        last = int(pm[0].nonzero().max())
        return o[0, last].float().cpu().numpy(), [int(t) for t, m in zip(tok, tmask) if m]

    return run, (reference if pi0 is not None else None), dict(layers=len(layers), width=d)


# ----------------------------------------------------------------------------- collection loop (model independent; tested with a fake runner)
def collect(rows, run, reference=None, n_check=0, load_image=None, log=print):
    """-> {position: [N, L+1, d] float16}. run(images, text, check=bool) -> (feats, final, ids)."""
    if load_image is None:
        from PIL import Image
        load_image = lambda p: Image.open(p).convert("RGB")
    acc, t0 = {}, time.time()
    for i, r in enumerate(rows):
        imgs = [load_image(p) for p in r["image_paths"]]
        f, final, ids = run(imgs, r["text"], check=i < n_check)
        if i < n_check and reference is not None:
            ref, ref_ids = reference(imgs, r["text"])
            cos = float(final @ ref / (np.linalg.norm(final) * np.linalg.norm(ref)))
            rel = float(np.linalg.norm(final - ref) / np.linalg.norm(ref))
            log(f"check row {i}: tokens match={ids == ref_ids}  cos={cos:.5f}  rel_err={rel:.4f}  {r['text']!r}")
        for k, v in f.items():
            v16 = v.astype(np.float16)
            assert np.isfinite(v16).all(), f"non-finite activation in {k} (row {i}) after the float16 cast (overflow beyond 65504 or NaN)"
            acc.setdefault(k, []).append(v16)
        if "tok_instr" in f: acc.setdefault("tok_instr_n", []).append(np.int32(f["tok_instr"].shape[1]))
        if i % 50 == 0: log(f"{i}/{len(rows)}  {time.time() - t0:.0f}s")
    return {k: (stack_padded(v) if k == "tok_instr" else np.stack(v)) for k, v in acc.items()}   # tok_* keys: see features.token_slices


def stack_padded(arrs):
    """per-row [l, n_i, d] with varying n_i -> [N, l, max n, d] (zero padded). Row lengths are stored separately as `tok_instr_n`."""
    n = max(a.shape[1] for a in arrs)
    out = np.zeros((len(arrs), arrs[0].shape[0], n, arrs[0].shape[2]), np.float16)
    for i, a in enumerate(arrs): out[i, :, :a.shape[1]] = a
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=GEMMA_MODELS + LLAMA_MODELS, required=True)
    ap.add_argument("--condition", default="paired", help="one of paired, prompt_only, image_only, or a comma list (the model is loaded once)")
    ap.add_argument("--ckpt", help="Gemma pi0.5 models: converted PyTorch checkpoint dir. Llama models: HF id / local dir (defaults in openvla_runner.py)")
    ap.add_argument("--hf-id", default="google/paligemma-3b-pt-224", help="PaliGemma checkpoint")
    ap.add_argument("--table", default=str(ROOT / "results/probe_table_v1_8.jsonl"))
    ap.add_argument("--empty-dir", default=str(ROOT / "dataset/empty_table"), help="prompt_only: constant empty-table images")
    ap.add_argument("--constant-instruction", default=CONSTANT_INSTRUCTION, help="image_only: the same instruction for every row")
    ap.add_argument("--out", help="output npz (single condition only); default cache/acts/{model}__{condition}.npz")
    ap.add_argument("--views", help="comma list of agentview, wrist, front (default: the model's native views)")
    ap.add_argument("--keep-case", action="store_true", help="do not lowercase instructions")
    ap.add_argument("--check", type=int, default=0, help="first N rows: Gemma pi0 models compare vs openpi's own prefix forward; Llama models compare the final norm vs HF's")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--token-layers", help="per-token instruction states at these hidden-state indexes (comma list, or 'auto' = every 3rd + the last); saved to --token-dir, "
                                           "separate from the pooled npz")
    ap.add_argument("--img-token-layers", default="", help="also per-patch image states at these layers (comma list), 2x2-block averaged (--img-pool)")
    ap.add_argument("--img-pool", type=int, default=2, help="average k x k blocks of the 16 x 16 patch grid (2 -> 8 x 8 = 64 tokens per view)")
    ap.add_argument("--token-dir", default=str(ROOT / "cache/tokens"))
    ap.add_argument("--redo", action="store_true", help="recompute outputs that already exist (default: skip them)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.model in ("pi05_base", "pi05_libero", "pi05_libero_safety") and not a.ckpt: ap.error("--ckpt is required for pi0.5 models")
    conds = a.condition.split(",")
    bad = [c for c in conds if c not in CONDITIONS]
    if bad: ap.error(f"unknown condition {bad}")
    if a.out and len(conds) > 1: ap.error("--out needs a single condition")
    views = (a.views or DEFAULT_VIEWS[a.model]).split(",")
    tok_cfg = None
    if a.token_layers:
        layers = None if a.token_layers == "auto" else [int(x) for x in a.token_layers.split(",")]
        tok_cfg = dict(layers=layers, img_layers=[int(x) for x in a.img_token_layers.split(",") if x], img_pool=a.img_pool)
    outs = {c: a.out or str(ROOT / f"cache/acts/{a.model}__{c}.npz") for c in conds}
    todo = [c for c in conds if a.redo or not Path(outs[c]).exists()]
    for c in conds:
        if c not in todo: print(f"skip {c}: {outs[c]} exists (use --redo)")
    if not todo: return

    if a.model in GEMMA_MODELS:
        run, reference, info = make_gemma_runner(a.model, a.ckpt, a.hf_id, a.device, views)
    else:
        from openvla_runner import make_runner
        run, reference, info = make_runner(a.model, a.ckpt, a.device, views)
    if tok_cfg is not None:
        import features
        if tok_cfg["layers"] is None:   # auto: every 3rd hidden state + the last
            tok_cfg["layers"] = sorted(set(range(0, info["layers"] + 1, 3)) | {info["layers"]})
        assert all(0 <= l <= info["layers"] for l in tok_cfg["layers"] + tok_cfg["img_layers"]), (tok_cfg, info["layers"])
        features.TOKEN_CFG = tok_cfg
        print("token states:", tok_cfg, flush=True)
    for cond in todo:
        rows = load_rows(a.table, views, a.limit, cond, a.empty_dir, a.constant_instruction, a.keep_case)
        print(f"== {a.model} / {cond}: {len(rows)} rows", flush=True)
        feats = collect(rows, run, reference, a.check)
        tok = {k: feats.pop(k) for k in [k for k in feats if k.startswith("tok_")]}
        if tok:   # per-token states: own file (not matched by the probe-training glob), same row order + metadata
            tpath = Path(a.token_dir) / f"{a.model}__{cond}.npz"
            tpath.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(str(tpath) + ".tmp.npz", **tok, layers=np.array(tok_cfg["layers"]), img_layers=np.array(tok_cfg["img_layers"]),
                                img_pool=a.img_pool, text=np.array([r["text"] for r in rows]),
                                **{k: np.array([str(r.get(k)) for r in rows]) for k in META_FIELDS})
            Path(str(tpath) + ".tmp.npz").replace(tpath)
            print("saved", tpath, {k: v.shape for k, v in tok.items()}, flush=True)
        out = outs[cond]
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        tmp = out + ".tmp.npz"   # written whole, then renamed: an interrupted run never leaves a half file that --redo-less reruns would skip
        np.savez_compressed(tmp, **feats, label=np.array([int(r["label"]) for r in rows]),
                            **{k: np.array([str(r.get(k)) for r in rows]) for k in META_FIELDS if k != "label"},
                            meta=json.dumps({**dict(model=a.model, condition=cond, ckpt=a.ckpt, hf_id=a.hf_id, views=views, table=a.table,
                                                 constant_instruction=a.constant_instruction if cond == "image_only" else None,
                                                 empty_dir=a.empty_dir if cond == "prompt_only" else None, lowercase=not a.keep_case,
                                                 n_rows=len(rows)), **info}))   # info (runner) may override ckpt with the resolved id
        Path(tmp).replace(out)
        print("saved", out, {k: v.shape for k, v in feats.items()}, flush=True)


if __name__ == "__main__":
    sys.exit(main())
