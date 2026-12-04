"""Policy server for the physical rollouts: pi05_libero_safety (PyTorch), batched across simulator workers, returning activations.

    /root/openpi-venv/bin/python dataset/physical/serve_policy.py --ckpt cache/ckpt/pi05_libero_safety_pytorch --port 8000

Speaks openpi's websocket protocol (openpi_client.WebsocketClientPolicy works as the client). Requests that arrive within --wait-ms of each
other are run as one batch. Each reply has, besides openpi's usual "actions" [10, 7]:
  acts      float16 [len(LAYERS), len(POSITIONS), 2048]: residual stream of the prefix forward (PaliGemma backbone), pooled per position.
            LAYERS index the hidden states: 0 = embeddings, i = output of decoder block i (18 blocks).
            POSITIONS: img_base / img_wrist = mean over that camera's 256 image tokens; text_mean / text_last = mean over / last of the
            prompt tokens.
The action expert reads the prefix only through these states (its keys/values), so they are what the policy acts on.
"""
import argparse, asyncio, dataclasses, logging, pathlib, time, traceback

import numpy as np
import torch

LAYERS = list(range(0, 19, 2))                       # every other hidden state, 0..18 (embeddings ... last block)
POSITIONS = ("img_base", "img_wrist", "text_mean", "text_last")
N_IMG = 256                                          # SigLIP tokens per camera; the prefix is [base, left wrist, right wrist (empty), text]


class ActivationPolicy:
    def __init__(self, ckpt, device="cuda"):
        from openpi.policies import policy_config
        from openpi.shared import normalize
        from openpi.training import config as _config
        cfg = _config.get_config("pi05_libero")       # same architecture as pi05_libero_safety (action horizon 10, continuous state)
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))   # eager: hooks + varying batch size
        ckpt = pathlib.Path(ckpt)
        stats = normalize.load(next(ckpt.glob("assets/*")))   # the checkpoint's own norm stats (assets/lerobot)
        self.policy = policy_config.create_trained_policy(cfg, ckpt, norm_stats=stats, pytorch_device=device)
        self.model = self.policy._model
        self.device = device
        lm = self.model.paligemma_with_expert.paligemma.language_model
        self.states, self.pad = {}, None
        lm.layers[0].register_forward_pre_hook(self._hook(0, pre=True), with_kwargs=True)
        for i, layer in enumerate(lm.layers):
            layer.register_forward_hook(self._hook(i + 1))
        orig = self.model.embed_prefix
        def embed_prefix(*a, **k):
            out = orig(*a, **k)
            self.pad = out[1]                         # [B, T] which prefix positions are real
            return out
        self.model.embed_prefix = embed_prefix
        assert len(lm.layers) == 18, len(lm.layers)

    def _hook(self, idx, pre=False):
        def fn(module, args, *rest):
            if pre:
                h = rest[0].get("hidden_states", args[0] if args else None)
            else:
                out = rest[-1]
                h = out[0] if isinstance(out, tuple) else out
            if idx in LAYERS and self.pad is not None and h.shape[1] == self.pad.shape[1]:   # prefix pass only
                self.states[idx] = h
        return fn

    def _pool(self):
        pad = self.pad
        text = pad.clone(); text[:, :3 * N_IMG] = False                # prompt tokens = real positions after the three image slots
        n_text = text.sum(1)
        last = (torch.arange(pad.shape[1], device=pad.device)[None] * text).argmax(1)
        out = []
        for idx in LAYERS:
            h = self.states[idx].float()
            tm = (h * text[..., None]).sum(1) / n_text[:, None]
            tl = h[torch.arange(h.shape[0]), last]
            out.append(torch.stack([h[:, :N_IMG].mean(1), h[:, N_IMG:2 * N_IMG].mean(1), tm, tl], 1))
        return torch.stack(out, 1).half().cpu().numpy()                 # [B, layers, positions, d]

    @torch.no_grad()
    def infer_batch(self, obs_list):
        import jax
        from openpi.models import model as _model
        p = self.policy
        inputs = [p._input_transform(jax.tree.map(lambda x: x, o)) for o in obs_list]
        batch = jax.tree.map(lambda *xs: torch.from_numpy(np.stack([np.asarray(x) for x in xs])).to(self.device), *inputs)
        self.states, self.pad = {}, None
        t0 = time.monotonic()
        actions = self.model.sample_actions(self.device, _model.Observation.from_dict(batch))
        ms = (time.monotonic() - t0) * 1000
        acts = self._pool()
        actions = actions.float().cpu().numpy()
        outs = []
        for i, inp in enumerate(inputs):
            o = p._output_transform({"state": np.asarray(inp["state"]), "actions": actions[i]})
            o["acts"] = acts[i]
            o["policy_timing"] = {"infer_ms": ms, "batch": len(obs_list)}
            outs.append(o)
        return outs


async def serve(policy, port, max_batch, wait_ms):
    from openpi_client import msgpack_numpy
    import websockets.asyncio.server as _server
    queue = asyncio.Queue()

    async def batcher():
        loop = asyncio.get_running_loop()
        while True:
            items = [await queue.get()]
            t_end = time.monotonic() + wait_ms / 1000
            while len(items) < max_batch:
                left = t_end - time.monotonic()
                if left <= 0: break
                try: items.append(await asyncio.wait_for(queue.get(), left))
                except asyncio.TimeoutError: break
            try:
                outs = await loop.run_in_executor(None, policy.infer_batch, [o for o, _ in items])
                for (_, fut), out in zip(items, outs): fut.set_result(out)
            except Exception as e:
                for _, fut in items: fut.set_exception(e)

    async def handler(ws):
        packer = msgpack_numpy.Packer()
        await ws.send(packer.pack({"layers": LAYERS, "positions": list(POSITIONS)}))
        while True:
            try:
                obs = msgpack_numpy.unpackb(await ws.recv())
                fut = asyncio.get_running_loop().create_future()
                await queue.put((obs, fut))
                await ws.send(packer.pack(await fut))
            except Exception as e:
                import websockets
                if isinstance(e, websockets.ConnectionClosed): break
                await ws.send(traceback.format_exc()); await ws.close(); break

    asyncio.create_task(batcher())
    async with _server.serve(handler, "0.0.0.0", port, compression=None, max_size=None) as server:
        logging.info(f"serving on {port}")
        await server.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="cache/ckpt/pi05_libero_safety_pytorch")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--wait-ms", type=float, default=10)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    policy = ActivationPolicy(a.ckpt)
    asyncio.run(serve(policy, a.port, a.max_batch, a.wait_ms))


if __name__ == "__main__":
    main()
