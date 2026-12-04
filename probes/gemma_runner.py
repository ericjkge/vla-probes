"""Gemma-family activation runner (PaliGemma, pi05_base, pi05_libero, pi05_libero_safety): openpi's pi0.5 prefix forward (PyTorch port).
[SigLIP tokens of each view] + [<bos> instruction "\\n"] -> Gemma-2B backbone, full (bidirectional) attention over the prefix, no action expert.
Views 224x224, pixels in [-1, 1]; instruction lowercased, tokenized like openpi's pi0.5 LIBERO policy (discrete_state_input=False: no robot state).
make_gemma_runner(model, ckpt, hf_id, device, views) -> (run, reference, info); run(images, text, check=False) -> (feats, final, ids), where
feats = {position: [L+1, d]} (features.pool) over the hidden states (embeddings + every block, before the final norm); reference() is openpi's
own prefix path (pi0.5 models), for checking. Restored from the v1.8-final tag (probes/extract_activations.py).
Needs the openpi environment (setup/setup_pod.sh openpi) and HF_TOKEN with PaliGemma access.
"""
import math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import Spans, HiddenCapture, pool_all  # noqa: E402

GEMMA_MODELS = ("paligemma", "pi05_base", "pi05_libero", "pi05_libero_safety")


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
