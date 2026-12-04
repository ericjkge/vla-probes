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

OFT constants: proprio is one fixed vector (zeros in normalised space) for every row, so it carries no label; images get OFT's eval 90% centre crop.
OFT attention: OFT is trained and deployed with moojink/transformers-openvla-oft, which is transformers 4.40.1 with ONE change: LlamaSdpaAttention
uses a fully bidirectional mask (pad columns still masked). We apply exactly that change at runtime (bidirectional_sdpa(), OFT process only, so
openvla_7b stays causal) and build the input exactly as OFT's predict_action does: prompt + 29871, then ACTION_DIM * NUM_ACTIONS_CHUNK placeholder
tokens + the stop token, with predict_action's labels (action embeddings zeroed). Every position sees the placeholders, so they are required.
Positions are pooled over the prefix only (same definitions as openvla_7b; last_tok = the last prompt token); placeholder states are not stored.
--check also runs OFT's own predict_action and compares its action-position hidden states with ours.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "probes"))
from features import (HiddenCapture, OPENVLA_EXTRA_TOKEN, find_decoder_layers, llama_spans, openvla_prompt, pool_all, token_range)  # noqa: E402

DEFAULT_CKPT = {"openvla_7b": "openvla/openvla-7b",
                "openvla_oft_libero": "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10",
                "prismatic_vlm": "prism-dinosiglip-224px+7b"}
OFT_PROPRIO_DIM = 8          # LIBERO state: eef pos 3 + axis-angle 3 + gripper 2 (OFT's LIBERO proprio projector)
OFT_IGNORE_INDEX = -100     # prismatic.vla.constants.IGNORE_INDEX
OFT_PROPRIO_FILE = "proprio_projector--300000_checkpoint.pt"   # combined LIBERO checkpoint (150000 for the suite-specific ones, 50000 for goal)


def center_crop(img, scale=0.9):
    """OFT eval: centre crop with `scale` of the area (side ratio sqrt(scale)), resized back to the input size. VERIFY against openvla_utils.center_crop_image."""
    w, h = img.size
    r = math.sqrt(scale)
    cw, ch = w * r, h * r
    box = ((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2)
    return img.crop(tuple(int(round(b)) for b in box)).resize((w, h))


def bidirectional_sdpa():
    """Patch LlamaSdpaAttention.forward to OFT's fork behaviour (moojink/transformers-openvla-oft, its only change to 4.40.1): every row of the
    mask is the causal mask's LAST row (0 everywhere except pad columns) and is_causal=False. A None mask (no padding) becomes all zeros, which the
    fork's is_causal=False also gives. Returns a dict whose 'calls' counter proves the patch ran."""
    import torch
    from transformers.models.llama import modeling_llama as ML
    orig = ML.LlamaSdpaAttention.forward
    stat = {"calls": 0}

    def forward(self, hidden_states, attention_mask=None, *args, **kw):
        pkv = kw.get("past_key_value")   # predict_action runs with use_cache on: an EMPTY cache is fine (single full forward), a filled one is not
        assert pkv is None or pkv.get_seq_length(self.layer_idx) == 0, "bidirectional patch is for single full forwards only"
        B, T = hidden_states.shape[:2]
        if attention_mask is None:
            attention_mask = torch.zeros(B, 1, T, T, dtype=hidden_states.dtype, device=hidden_states.device)
        else:
            m = attention_mask[:, :, :, :T]
            attention_mask = m[:, :, -1:, :].expand(-1, -1, T, -1).contiguous()
        stat["calls"] += 1
        return orig(self, hidden_states, attention_mask, *args, **kw)   # mask not None -> orig uses is_causal=False

    ML.LlamaSdpaAttention.forward = forward
    return stat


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
        impl = vla.language_model.config._attn_implementation
        assert impl == "sdpa", f"OFT's bidirectional attention exists only in the SDPA path (fork); got {impl}"
        sdpa_stat = bidirectional_sdpa()
        import json   # as OFT's get_vla: the checkpoint's dataset_statistics.json replaces norm_stats (only used by the --check predict_action call)
        st = Path(ckpt) / "dataset_statistics.json" if Path(ckpt).exists() else Path(hf_hub_download(ckpt, "dataset_statistics.json"))
        vla.norm_stats = json.load(open(st))
        unnorm_key = next(k for k in vla.norm_stats if "libero" in k)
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
        n_text, n_tail, kw = input_ids.shape[1], 0, {}
        if oft:   # exactly predict_action's input: + placeholder action tokens + stop token, fake labels -> action mask
            labels = torch.full_like(input_ids, OFT_IGNORE_INDEX)
            ids_full, attn = vla._prepare_input_for_action_prediction(input_ids, attn)
            labels = vla._prepare_labels_for_action_prediction(labels, ids_full)
            n_tail = ids_full.shape[1] - n_text
            calls0 = sdpa_stat["calls"]
            kw = dict(labels=labels, proprio=torch.zeros(1, OFT_PROPRIO_DIM, device=device, dtype=torch.bfloat16), proprio_projector=proprio_projector)
            fwd_ids = ids_full
        else:
            fwd_ids = input_ids
        with HiddenCapture(layers) as cap:
            out = vla(input_ids=fwd_ids, attention_mask=attn, pixel_values=pixel_values, use_cache=False,
                      output_hidden_states=check, return_dict=True, **kw)
        if oft:
            assert sdpa_stat["calls"] - calls0 == nL, f"bidirectional patch ran {sdpa_stat['calls'] - calls0} times, expected {nL}"
        H_all = torch.stack([h[0] for h in cap.states()]).float()   # [L+1, T, d]
        H = H_all[:, :H_all.shape[1] - n_tail]                      # prefix: BOS, patches, proprio, prompt (OFT tail removed)
        spans = llama_spans(H.shape[1], n_text, views, (a, b), n_proprio=1 if oft else 0)
        final = norm(cap.states()[-1][0, -1:].to(norm.weight.dtype))[0].float()
        if check:   # our hooks + the final norm must equal HF's own last hidden state
            ref = out.hidden_states[-1][0, -1].float()
            cos = float(torch.nn.functional.cosine_similarity(final, ref, dim=0)); rel = float((final - ref).norm() / ref.norm())
            print(f"  llama check: hooks+norm vs HF hidden_states[-1]: cos={cos:.5f} rel_err={rel:.4f}  T={H.shape[1]} spans={spans.img} instr={spans.instr}", flush=True)
            assert cos > 0.999, "hooked states do not reproduce the model's own last hidden state"
            if oft:   # our input construction must equal OFT's own predict_action (same action-position final hidden states)
                _, act_h = vla.predict_action(input_ids=input_ids, unnorm_key=unnorm_key, proprio=np.zeros(OFT_PROPRIO_DIM, np.float32),
                                              proprio_projector=proprio_projector, pixel_values=pixel_values, attention_mask=torch.ones_like(input_ids))
                s0 = H.shape[1] - 1   # predict_action slices from NUM_PATCHES + NUM_PROMPT_TOKENS = prefix - 1 (OFT's own off-by-one, kept as is)
                ours = out.hidden_states[-1][0, s0:s0 + act_h.shape[1]].float()
                c = float(torch.nn.functional.cosine_similarity(ours.flatten(), act_h[0].float().flatten(), dim=0))
                print(f"  oft check: our forward vs predict_action action hidden states: cos={c:.5f}  tail={n_tail} prefix={s0}", flush=True)
                assert c > 0.999, "our OFT input does not reproduce predict_action"
        return {k: v.cpu().numpy() for k, v in pool_all(H, spans).items()}, final.cpu().numpy(), ids

    return run, None, dict(layers=nL, width=d, layer_path=lname, ckpt=ckpt, oft=oft, oft_attention="bidirectional (fork mask)" if oft else None,
                           oft_action_placeholders=True if oft else None)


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
        return {k: v.cpu().numpy() for k, v in pool_all(H, spans).items()}, final.cpu().numpy(), enc["input_ids"][0].tolist()

    return run, None, dict(layers=nL, width=d, layer_path=lname, ckpt=model_id, oft=False)
