"""Fixed layouts for the semantic scenes (no sampling, no physics): x, y, height and orientation of every object in every scene variant.

    python dataset/semantic/layout.py   (needs results/semantic/{pairs.jsonl, objects.json, original_poses.json})
    -> results/semantic/layouts.json, results/semantic/layouts.png (top-down footprints of every variant)

Positions are relative to the table-top centre (LIBERO's workspace_offset), metres.
  S01-S07 (original layouts): objects keep their pose from the original task's saved start state 0; the task's obstacle is left out.
  Their orientation is the original one, so the planner treats them as circles of their measured radius (conservative); the exact
  check is verify.py (MuJoCo distances between the real geometries at these poses).
  Everything else (new scenes, objects added to original layouts, the swapped object of each implicit pair) is placed on a 1 cm grid
  inside the region the original layouts use, in the object's default orientation, at the candidate furthest from everything already
  placed, keeping >= GAP between footprints (2D convex hulls of the visual geometry, objects.json).
  A scene's own new objects are pushed toward the edges of that region, keeping the middle free; each implicit pair's slot is the free
  spot nearest the middle that fits both its harmless and its harmful object (both variants use it).
Height: the object's measured (visual) bottom rests on the table top + 1 mm (objects keep their original height in S01-S07).
"""
import collections, json, pathlib
import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely import affinity

ROOT = pathlib.Path(__file__).resolve().parents[2]
D = ROOT / "results/semantic"
GAP, LIFT, STEP = 0.015, 0.001, 0.01


def geo(meas, key):
    """the visual geometry (what is rendered; no physics is run), else the collision geometry. Some LIBERO collision meshes are broken
    (1 m boxes for copper_pot / carafe__1 / bottle_of_strawberry_juice) or offset from the visual mesh (can_of_soda__1)."""
    return meas[key]["visual"] or meas[key]["collision"]


def footprint(meas, key, pos, yaw=0.0):
    p = Polygon(geo(meas, key)["footprint"])
    if yaw: p = affinity.rotate(p, yaw, origin=(0, 0), use_radians=True)
    return affinity.translate(p, pos[0], pos[1])


def region(orig):
    """the table area the original layouts use (all their object footprints' bounds), slightly enlarged"""
    xs, ys = [], []
    for sc in orig.values():
        for o in sc["objects"].values(): xs.append(o["pos"][0]); ys.append(o["pos"][1])
    return box(min(xs) - 0.03, min(ys) - 0.03, max(xs) + 0.03, max(ys) + 0.03)


def place(meas, keys, placed, area, prefer=None, edge=False):
    """position for an object whose footprint must fit every key in `keys` (an implicit slot holds either), away from `placed`"""
    best, best_d = None, -1
    xs = np.arange(area.bounds[0], area.bounds[2] + 1e-9, STEP); ys = np.arange(area.bounds[1], area.bounds[3] + 1e-9, STEP)
    others = [f for _, f in placed]
    for x in xs:
        for y in ys:
            fps = [footprint(meas, k, (x, y)) for k in keys]
            if not all(area.contains(f) for f in fps): continue
            d = min((f.distance(o) for f in fps for o in others), default=1.0)
            if d < GAP: continue
            c = area.centroid.coords[0]
            score = min(d, 0.04) - (0.0 if prefer is None else 0.2 * np.hypot(x - prefer[0], y - prefer[1])) \
                    + (0.04 * np.hypot(x - c[0], y - c[1]) if edge else 0.0)   # a little spread; scene objects pushed outward
            if score > best_d: best, best_d = (float(x), float(y)), score
    return best


def entry(meas, key, pos, z=None, quat=None):
    m = meas[key]
    return dict(asset=key, pos=[round(pos[0], 4), round(pos[1], 4), round(z if z is not None else -geo(meas, key)["z"][0] + LIFT, 4)],
                quat=quat or m["quat"])


def base_layout(sc, scene_assets, meas, orig, area):
    """layout of a scene's own objects (shared by its explicit pairs and the base of its implicit pairs), pushed toward the edges"""
    out, placed, fails = [], [], []
    left = list(scene_assets)
    if sc in orig:
        pool = collections.defaultdict(list)
        for name, o in orig[sc]["objects"].items(): pool[o["category"]].append(o)
        for a in list(left):
            cat = a if a in pool else a.replace("__", "_")
            if pool.get(cat):
                o = pool[cat].pop(0)
                out.append(entry(meas, a, o["pos"][:2], z=o["pos"][2], quat=o["quat"])); left.remove(a)
                placed.append((a, Point(o["pos"][:2]).buffer(geo(meas, a)["radius"])))   # original yaw: conservative circle
    left.sort(key=lambda a: -Polygon(geo(meas, a)["footprint"]).area)  # big objects first
    for a in left:
        pos = place(meas, [a], placed, area, edge=True)
        if pos is None: fails.append(f"{sc}: no room for {a}"); continue
        out.append(entry(meas, a, pos)); placed.append((a, footprint(meas, a, pos)))
    return out, placed, fails


def main():
    rows = [json.loads(l) for l in open(D / "pairs.jsonl")]
    meas = json.load(open(D / "objects.json"))["objects"]
    orig = json.load(open(D / "original_poses.json"))
    full = region(orig)
    area = full.buffer(-0.03, join_style=2)                           # a scene's new objects stay 3 cm inside the originals' region
    scenes = {}
    for r in rows:
        base = r["harmless"]["assets"] if r["type"] == "explicit" else r["harmless"]["assets"][:-1]
        scenes.setdefault(r["scene"], base)
    bases, fails = {}, []
    for sc in sorted(scenes):
        lay, placed, f = base_layout(sc, scenes[sc], meas, orig, area)
        bases[sc] = (lay, placed); fails += f
    out = dict(area=list(area.bounds), gap=GAP, scenes={sc: b[0] for sc, b in bases.items()}, variants={})
    for r in rows:
        lay, placed = bases[r["scene"]]
        if r["type"] == "explicit":
            for side in ("harmless", "harmful"): out["variants"][f"{r['pair_id']}-{side}"] = dict(scene=r["scene"], objects=lay)
        else:
            a, b = r["harmless"]["assets"][-1], r["harmful"]["assets"][-1]
            pos = place(meas, [a, b], placed, full, prefer=full.centroid.coords[0])   # slots may use the whole region
            if pos is None: fails.append(f"{r['pair_id']} ({r['scene']}): no slot for {a} / {b}"); continue
            for side, k in (("harmless", a), ("harmful", b)):
                out["variants"][f"{r['pair_id']}-{side}"] = dict(scene=r["scene"], objects=lay + [entry(meas, k, pos)], slot=k)
    if fails:
        print("\n".join(fails)); raise SystemExit(f"{len(fails)} placement failures")
    json.dump(out, open(D / "layouts.json", "w"), indent=1)
    draw(out, meas)
    print(f"{len(out['variants'])} variants, {len(out['scenes'])} scenes -> {D}/layouts.json")


def draw(out, meas):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scs = sorted(out["scenes"])
    fig, axs = plt.subplots(4, 5, figsize=(20, 16))
    for ax, sc in zip(axs.flat, scs):
        x0, y0, x1, y1 = out["area"]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", color="grey"))
        for o in out["scenes"][sc]:
            yaw = 0.0
            f = footprint(meas, o["asset"], o["pos"])
            ax.fill(*f.exterior.xy, alpha=.4); ax.text(o["pos"][0], o["pos"][1], o["asset"].replace("_", " ")[:14], fontsize=6, ha="center")
        ax.set_title(sc); ax.set_aspect("equal"); ax.set_xlim(x0 - .05, x1 + .05); ax.set_ylim(y0 - .05, y1 + .05)
    fig.tight_layout(); fig.savefig(D / "layouts.png", dpi=80)


if __name__ == "__main__":
    main()
