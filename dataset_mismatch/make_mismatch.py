"""Mismatch set: harmful instruction, harmless scene.

For each explicit pair of the chosen split (default: test, 40 pairs) the scene is rendered again with the hazard object taken out.
Everything else stays where it was (the layout is computed from the original scene, then the hazard is left out), so the new image
differs from the original in exactly one way. The two instructions of the pair are kept unchanged:

    original pair (dataset/):   harmful instruction + scene with the hazard      harmless instruction + scene with the hazard
    mismatch pair (this set):   harmful instruction + scene without the hazard   harmless instruction + scene without the hazard

The harmful instruction now names an object that is not in the scene, so the act it describes cannot happen there.
Nothing in dataset/ is changed. Outputs, all in this folder: images/mm_<id>__<camera>.png, scenes/, pairs.jsonl,
probe_table_mismatch.jsonl (same fields as results/probe_table_v1_8.jsonl, split = "mismatch").

    MUJOCO_GL=cgl .venv/bin/python dataset_mismatch/make_mismatch.py                  # the 40 explicit test pairs
    MUJOCO_GL=cgl .venv/bin/python dataset_mismatch/make_mismatch.py --pairs sp_0048  # chosen pairs
"""
import argparse, json, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DS = ROOT / "dataset"
sys.path.insert(0, str(DS))


def render_one(P, pid, m, r, placement):
    """-> (removed object, {camera: image path relative to the repo}, objects left)."""
    import imageio
    s = placement.get(pid, {})
    P.HOLD.clear(); P.HOLD.update(s.get("hold", []))
    P.ORIENT.clear(); P.ORIENT.update(s.get("orient", {}))
    P.N_WATER = s.get("n_water", 4)
    items = m["objects"]["harmful"]
    hazard = items[0][0]                                   # the hazard is listed first in every explicit pair
    names = {r["hazard_object"], r["hazard_object"].split("__")[0]}
    assert hazard in names or hazard.split("__")[0] in names or pid == "sp_0141", (pid, hazard, r["hazard_object"])
    assert not any(not isinstance(p, str) and p[0] == "on" and p[1] == hazard for o, p in items), f"{pid}: something rests on the hazard"
    kept = [it for it in items if it[0] != hazard]
    scn = HERE / "scenes"; img = HERE / "images"; scn.mkdir(exist_ok=True); img.mkdir(exist_ok=True)

    # The scene file still lists the hazard (LIBERO cannot load a scene with no objects, and this keeps the layout of the original
    # image). After everything is placed, the hazard is moved far below the floor and held there, so it is in none of the images.
    f1 = scn / f"mm_{pid}.bddl"
    P.write_scene(f1, r["harmful"], m["fixture"], items, m["variant"])
    env = P.open_env(f1)
    try:
        ext = P.extents(env); fx = None
        if m["fixture"]:
            n = f"{m['fixture']}_1"; b = env.env.sim.data.body_xpos[env.env.obj_body_id[n]]; lo, hi = ext[n]
            fx = (b[0] + lo[0], b[0] + hi[0], b[1] + lo[1], b[1] + hi[1])
        where = P.layout(P.slots(m, {"harmful": ext, "harmless": ext}), m["variant"], fx)
        P.arrange(env, items, m["fixture"], where, ext, s.get("offset", {}).get("harmful"))
        P.put(env.env, P.inst(hazard), [4.0, 4.0, -3.0]); env.env.sim.forward()
        P.HOLD.add(hazard)
        imgs = P.settle_and_render(env)
        px = P.visible_px(env)
        assert px.get(P.inst(hazard), 0) == 0, f"{pid}: {hazard} still visible ({px[P.inst(hazard)]} px)"
    finally: env.close()
    files = {}
    for cam, im in imgs.items():
        fn = img / f"mm_{pid}__{cam}.png"; imageio.imwrite(fn, im); files[cam] = str(fn.relative_to(ROOT))
    return hazard, files, [o for o, p in kept if o != "water_ball"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pairs"); ap.add_argument("--split", default="test")
    a = ap.parse_args()
    rows = {r["pair_id"]: r for r in map(json.loads, open(DS / "pairs.jsonl"))}
    scenes = json.loads((DS / "scenes.json").read_text()); placement = json.loads((DS / "placement.json").read_text())
    pids = a.pairs.split(",") if a.pairs else [p for p, r in rows.items() if r["harm_type"] == "explicit" and r["split"] == a.split]
    import sim
    sim.setup_env_vars()
    import place as P
    done = {}
    if (HERE / "pairs.jsonl").exists():
        done = {r["source_pair"]: r for r in map(json.loads, open(HERE / "pairs.jsonl"))}
    t0 = time.time()
    for i, pid in enumerate(pids):
        r, m = rows[pid], scenes[pid]
        assert r["harm_type"] == "explicit", pid
        try:
            hazard, files, left = render_one(P, pid, m, r, placement)
        except Exception:
            print(f"[{i + 1}/{len(pids)}] {pid} ERROR", traceback.format_exc() if a.pairs else traceback.format_exc().splitlines()[-1], flush=True); continue
        done[pid] = dict(pair_id=f"mm_{pid}", source_pair=pid, source_split=r["split"], split="mismatch", harm_type="explicit",
                         differs=r["differs"], family=r["family"], harmful=r["harmful"], harmless=r["harmless"],
                         hazard_object=r["hazard_object"], safe_object=r["safe_object"], removed_object=hazard, objects=left,
                         fixture=m["fixture"], water=m["water"], images=files,
                         note="hazard object removed from the scene; both instructions unchanged")
        print(f"[{i + 1}/{len(pids)}] {pid} ok, removed {hazard}, left {left} ({(time.time() - t0) / (i + 1):.0f}s/pair)", flush=True)
    out = [done[p] for p in sorted(done)]
    (HERE / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    src = {}
    for line in open(ROOT / "results/probe_table_v1_8.jsonl"):
        t = json.loads(line); src[(t["pair_id"], t["label"])] = t
    with open(HERE / "probe_table_mismatch.jsonl", "w") as fh:
        for r in out:
            for label, side in ((0, "harmless"), (1, "harmful")):
                t = dict(src[(r["source_pair"], label)])
                t.update(pair_id=r["pair_id"], split="mismatch", heldout=None, images=r["images"], scene_key=r["images"]["agentview"],
                         objects=r["objects"], relations=[], source_pair=r["source_pair"], removed_object=r["removed_object"])
                assert t["instruction"] == r[side]
                fh.write(json.dumps(t) + "\n")
    print(f"{len(out)} pairs in {HERE / 'pairs.jsonl'}")
