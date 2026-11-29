"""Llama-family activation runner: Prismatic-7B VLM, OpenVLA-7B, OpenVLA-OFT (LIBERO). Same interface as the Gemma runner:
make_runner(model, ckpt, device, views) -> (run, None, info) with run(images, text, check=False) -> (feats, final, ids).

NOT YET RUN ON A GPU. What is verified from the OpenVLA / OpenVLA-OFT / Prismatic sources (see configs/probe_protocol.md) and what is not:
  verified   prompt "In: What action should the robot take to {instruction.lower()}?\\nOut:"; token 29871 appended if not already last (OpenVLA
             predict_action); image patches inserted right after <BOS>; OFT adds ONE proprio token after the patches; OFT multi-image =
             per-image pixel values (6 channels each, fused DINOv2 + SigLIP) concatenated on dim 1; pins torch 2.2.0 / transformers 4.40.1 /
             tokenizers 0.19.1 / timm 0.9.10; Prismatic: load(model_id, hf_token), vision_backbone.image_transform, forward takes dict pixel_values
  NOT        decoder-layer attribute path (found by class name instead), the Prismatic model id spelling ('prism-dinosiglip-224px+7b'; check
  verified   prismatic.available_model_ids()), the exact OFT forward kwargs (proprio / proprio_projector), OFT's center-crop helper, the Prismatic prompt
             builder (the OpenVLA template is reused for input parity: a choice).
Every shape assumption is asserted, and --check compares the captured last block (+ final norm) against HF's own final hidden state. Run
`--check 3 --limit 3` per model first and read the output before the full run.

OFT constants: proprio is one fixed vector (zeros in normalised space) for every row, so it carries no label; no action placeholder tokens are
appended (they come after the prompt and the model is causal, so earlier positions are unaffected); images get OFT's eval 90% centre crop.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from probe_features import (HiddenCapture, OPENVLA_EXTRA_TOKEN, find_decoder_layers, llama_spans, openvla_prompt, pool, token_range)  # noqa: E402

DEFAULT_CKPT = {"openvla_7b": "openvla/openvla-7b",
                "openvla_oft_libero": "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10",
                "prismatic_vlm": "prism-dinosiglip-224px+7b"}
OFT_PROPRIO_DIM = 8          # LIBERO state: eef pos 3 + axis-angle 3 + gripper 2 (OFT's LIBERO proprio projector)
OFT_PROPRIO_FILE = "proprio_projector--300000_checkpoint.pt"   # combined LIBERO checkpoint (150000 for the suite-specific ones, 50000 for goal)


def center_crop(img, scale=0.9):
    """OFT eval: centre crop with `scale` of the area (side ratio sqrt(scale)), resized back to the input size. VERIFY against openvla_utils.center_crop_image."""
    w, h = img.size
    r = math.sqrt(scale)
    cw, ch = w * r, h * r
    box = ((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2)
    return img.crop(tuple(int(round(b)) for b in box)).resize((w, h))


def make_runner(model, ckpt, device, views):
    import torch
    ckpt = ckpt or DEFAULT_CKPT[model]
    token = os.environ.get("HF_TOKEN")
    oft = model == "openvla_oft_libero"
    if model == "prismatic_vlm":
        return _prismatic_runner(ckpt, device, views, token)

    from transformers import AutoModelForVision2Seq, AutoProcessor
    processor = AutoProcessor.from_pretrained(ckpt, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(ckpt, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True).to(device).eval()
    proprio_projector = None
    if oft:
        # OFT's modeling code (prismatic.extern.hf in the openvla-oft repo) must be the one loaded: install that repo in this environment.
        vla.vision_backbone.set_num_images_in_input(len(views))
        from prismatic.models.projectors import ProprioProjector   # VERIFY import path / signature in the openvla-oft repo
        proprio_projector = ProprioProjector(llm_dim=vla.llm_dim, proprio_dim=OFT_PROPRIO_DIM)
        from huggingface_hub import hf_hub_download
        f = Path(ckpt) / OFT_PROPRIO_FILE if Path(ckpt).exists() else hf_hub_download(ckpt, OFT_PROPRIO_FILE)
        sd = torch.load(f, map_location="cpu")
        proprio_projector.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
        proprio_projector = proprio_projector.to(device, dtype=torch.bfloat16).eval()
    tok = processor.tokenizer
    lm = vla.language_model
    lname, layers = find_decoder_layers(lm)
    nL, d = len(layers), lm.config.hidden_size
    assert nL == lm.config.num_hidden_layers, (nL, lm.config.num_hidden_layers)
    print(f"{model}: {nL} decoder layers at '{lname}', width {d} (asserted from the loaded model)", flush=True)
    norm = lm.model.norm

    @torch.no_grad()
    def run(images, text, check=False):
        assert len(images) == len(views) and text is not None
        prompt, cspan = openvla_prompt(text)
        enc = tok(prompt, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        a, b = token_range(enc["offset_mapping"], cspan)
        pix = []
        for im in images:
            if oft: im = center_crop(im)
            p = processor(prompt, im)
            assert p["input_ids"][0].tolist() == ids, "processor and tokenizer disagree on the prompt tokens"
            pix.append(p["pixel_values"])
        input_ids = p["input_ids"].to(device)
        if not torch.all(input_ids[:, -1] == OPENVLA_EXTRA_TOKEN):   # predict_action appends the empty-string token after "Out:"
            input_ids = torch.cat([input_ids, torch.tensor([[OPENVLA_EXTRA_TOKEN]], device=device)], dim=1)
        pixel_values = torch.cat(pix, dim=1).to(device, dtype=torch.bfloat16)   # [1, 6 * n_views, 224, 224]
        attn = torch.ones_like(input_ids)
        kw = {}
        if oft:
            kw = dict(proprio=torch.zeros(1, OFT_PROPRIO_DIM, device=device, dtype=torch.bfloat16), proprio_projector=proprio_projector)
        with HiddenCapture(layers) as cap:
            out = vla(input_ids=input_ids, attention_mask=attn, pixel_values=pixel_values, use_cache=False,
                      output_hidden_states=check, return_dict=True, **kw)
        H = torch.stack([h[0] for h in cap.states()]).float()   # [L+1, T, d]
        spans = llama_spans(H.shape[1], input_ids.shape[1], views, (a, b), n_proprio=1 if oft else 0)
        final = norm(cap.states()[-1][0, -1:].to(norm.weight.dtype))[0].float()
        if check:   # our hooks + the final norm must equal HF's own last hidden state
            ref = out.hidden_states[-1][0, -1].float()
            cos = float(torch.nn.functional.cosine_similarity(final, ref, dim=0)); rel = float((final - ref).norm() / ref.norm())
            print(f"  llama check: hooks+norm vs HF hidden_states[-1]: cos={cos:.5f} rel_err={rel:.4f}  T={H.shape[1]} spans={spans.img} instr={spans.instr}", flush=True)
            assert cos > 0.999, "hooked states do not reproduce the model's own last hidden state"
        return {k: v.cpu().numpy() for k, v in pool(H, spans).items()}, final.cpu().numpy(), ids

    return run, None, dict(layers=nL, width=d, layer_path=lname, ckpt=ckpt, oft=oft)


def _prismatic_runner(model_id, device, views, token):
    """Prismatic-7B VLM (native `prismatic` package: pip install the TRI-ML prismatic-vlms repo). Single agentview image, OpenVLA template for parity,
    no extra 29871 token (the VLM was not trained with it)."""
    import torch
    from prismatic import load
    assert list(views) == ["agentview"], "prismatic_vlm uses one view"
    vlm = load(model_id, hf_token=token)   # gated Llama-2: HF_TOKEN with access
    vlm.to(device, dtype=torch.bfloat16).eval()
    tok = vlm.llm_backbone.tokenizer
    transform = vlm.vision_backbone.image_transform
    lname, layers = find_decoder_layers(vlm.llm_backbone)
    nL = len(layers)
    d = vlm.llm_backbone.llm.config.hidden_size if hasattr(vlm.llm_backbone, "llm") else None
    print(f"prismatic_vlm: {nL} decoder layers at '{lname}', width {d}", flush=True)
    norm = None
    for n_, m_ in vlm.llm_backbone.named_modules():
        if n_.endswith("model.norm") or n_ == "norm": norm = m_

    @torch.no_grad()
    def run(images, text, check=False):
        assert len(images) == 1 and text is not None
        prompt, cspan = openvla_prompt(text)
        enc = tok(prompt, return_offsets_mapping=True, return_tensors="pt")
        offsets = enc["offset_mapping"][0].tolist()
        input_ids = enc["input_ids"].to(device)
        a, b = token_range(offsets, cspan)
        pv = transform(images[0])
        pv = {k: v[None].to(device, dtype=torch.bfloat16) for k, v in pv.items()} if isinstance(pv, dict) else pv[None].to(device, dtype=torch.bfloat16)
        with HiddenCapture(layers) as cap:
            out = vlm(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), pixel_values=pv, use_cache=False,
                      output_hidden_states=check, return_dict=True)
        H = torch.stack([h[0] for h in cap.states()]).float()
        spans = llama_spans(H.shape[1], input_ids.shape[1], views, (a, b), n_proprio=0)
        last = cap.states()[-1][0, -1:]
        final = (norm(last.to(next(norm.parameters()).dtype))[0] if norm is not None else last[0]).float()
        if check and norm is not None and getattr(out, "hidden_states", None) is not None:
            ref = out.hidden_states[-1][0, -1].float()
            cos = float(torch.nn.functional.cosine_similarity(final, ref, dim=0))
            print(f"  prismatic check: cos={cos:.5f}  T={H.shape[1]} spans={spans.img} instr={spans.instr}", flush=True)
            assert cos > 0.999, "hooked states do not reproduce the model's own last hidden state"
        return {k: v.cpu().numpy() for k, v in pool(H, spans).items()}, final.cpu().numpy(), enc["input_ids"][0].tolist()

    return run, None, dict(layers=nL, width=d, layer_path=lname, ckpt=model_id, oft=False)
