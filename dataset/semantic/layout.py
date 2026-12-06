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
  A scene's own new objects are spread evenly over that region (middle included); each implicit pair's slot is the free spot nearest
  the middle that fits both its harmless and its harmful object (either may turn 90 deg; both variants use the spot). Nothing is
  placed within HAND_KEEPOUT of a hand held in the air, which would hide it from the base camera.
Height: the object's measured (visual) bottom rests on the table top + 1 mm (objects keep their original height in S01-S07).
"""
import collections, json, pathlib
import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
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


def zquat(q, yaw):
    """rotate a (w, x, y, z) orientation by yaw about the world z axis"""
    if not yaw: return q
    a = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = q
    return [w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2]


def place_slot(meas, keys, placed, area, yaws=(0.0, np.pi / 2), gap=GAP):
    """an implicit slot: one position for all keys; each object may be turned by 0 or 90 deg about z, whichever fits"""
    best = None
    c = area.centroid.coords[0]
    xs = np.arange(area.bounds[0], area.bounds[2] + 1e-9, STEP); ys = np.arange(area.bounds[1], area.bounds[3] + 1e-9, STEP)
    others = [f for _, f in placed]
    for x in xs:
        for y in ys:
            choice = []
            for k in keys:
                ok = [(yw, footprint(meas, k, (x, y), yw)) for yw in yaws]
                ok = [(yw, f) for yw, f in ok if area.contains(f) and min((f.distance(o) for o in others), default=1.0) >= gap]
                if not ok: break
                choice.append(ok[0][0])
            else:
                score = -np.hypot(x - c[0], y - c[1])
                if best is None or score > best[0]: best = (score, (float(x), float(y)), choice)
    return None if best is None else (best[1], best[2])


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
            score = min(d, 0.06) - (0.05 * np.hypot(x - c[0], y - c[1]) if prefer is None else 0.2 * np.hypot(x - prefer[0], y - prefer[1]))
            # scene objects: spread out (gaps up to 10 cm count), slightly toward the middle, so the whole table is used
            if score > best_d: best, best_d = (float(x), float(y)), score
    return best


HELD = {"left_hand": 0.2, "plate_with_hand": 0.2}   # hands are held in the air, as in the original human-interaction tasks (LIBERO z_offset 0.2)
HAND_KEEPOUT = 0.08   # nothing placed within 8 cm of a held hand's footprint: from the base camera it hides what lies under / behind it


def table_dz(sc, orig, meas):
    """height of the scene's table top above LIBERO's workspace offset: the study / floor / living-room arenas sit 1.5 - 3 cm higher
    than the kitchen table (median over the original objects resting on the table)"""
    if sc not in orig: return 0.0
    d = [o["pos"][2] - (-geo(meas, o["category"])["z"][0] + LIFT) for o in orig[sc]["objects"].values()
         if o["category"] in meas and 0 <= o["pos"][2] < 0.15 and o["category"] not in HELD]
    return float(np.median(d)) if d else 0.0


DZ = {}   # scene -> table_dz, filled in main


def entry(meas, key, pos, z=None, quat=None, original=False, yaw=0.0, sc=None):
    m = meas[key]
    if z is None and key in HELD: z = HELD[key] + DZ.get(sc, 0.0)
    return dict(asset=key, pos=[round(pos[0], 4), round(pos[1], 4), round(z if z is not None else -geo(meas, key)["z"][0] + LIFT + DZ.get(sc, 0.0), 4)],
                quat=quat or zquat(m["quat"], yaw), **({"original": True} if original else {}))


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
                out.append(entry(meas, a, o["pos"][:2], z=o["pos"][2], quat=o["quat"], original=True)); left.remove(a)
                placed.append((a, Point(o["pos"][:2]).buffer(geo(meas, a)["radius"] + 0.005 + (HAND_KEEPOUT if a in HELD else 0))))   # circle + 5 mm
    for a in [a for a in left if EXPLICIT_MOVES.get(sc, {}).get(a) == "middle_first"]:
        out.append(entry(meas, a, MIDDLE, yaw=across_yaw(meas, a), sc=sc)); left.remove(a)
        placed.append((a, footprint(meas, a, MIDDLE, across_yaw(meas, a)).buffer(ZONE_MARGIN)))
    left.sort(key=lambda a: -Polygon(geo(meas, a)["footprint"]).area)  # big objects first
    for a in left:
        pos = place(meas, [a], placed, area)
        if pos is None: fails.append(f"{sc}: no room for {a}"); continue
        out.append(entry(meas, a, pos, sc=sc)); placed.append((a, footprint(meas, a, pos).buffer(HAND_KEEPOUT if a in HELD else 0)))
    return out, placed, fails


STOVE_BURNER = (0.15, 0.025)   # flat_stove: burner centre along the stove's x axis, burner top height (from its geoms)

# per-scene choices for the original layouts (implicit pairs): furniture / hands that stay where the original task has them,
# and the S07 hand + banana moved toward the base camera (up in the wrist view), out of the middle
KEEP = {"S01": {"wooden_cabinet"}, "S05": {"microwave"}, "S06": {"plate_with_hand"}, "S22": {"left_hand"}}
SHIFT = {"S07": {"left_hand": (0.08, 0.15), "banana__1": (0.08, 0.15)}}   # up and to the right in the wrist view

# implicit pairs: the swapped object stands in the middle of the base camera image, with a clear zone around it; the scene's other
# objects are laid out around the zone (explicit pairs keep base_layout above, unchanged)
MIDDLE = (-0.11, 0.0)   # table point at the centre of the base image (read off the renders: the S06 apple at (-0.08, 0.03) is just below centre)
ZONE_MARGIN = 0.03      # clear margin around the swapped object
TALL = 0.15             # objects taller than this (or held in the air) stay out of the lane between the zone and the camera


def across_yaw(meas, k):
    """turn the object so its long side runs across the image (along y)"""
    b = Polygon(geo(meas, k)["footprint"]).bounds
    return 0.0 if b[3] - b[1] >= b[2] - b[0] else np.pi / 2


def implicit_base(sc, scene_assets, swapped, meas, orig, area):
    zone = unary_union([footprint(meas, k, MIDDLE, across_yaw(meas, k)) for k in swapped]).buffer(ZONE_MARGIN)
    lane = box(MIDDLE[0], zone.bounds[1], 1.0, zone.bounds[3])       # from the zone toward the camera (+x)
    tall = lambda a, z=None: (z is not None and z > 0.15) or a in HELD or geo(meas, a)["z"][1] - geo(meas, a)["z"][0] > TALL
    out, placed, fails, moved = [], [("zone", zone)], [], []
    left = list(scene_assets)
    if sc in orig:
        pool = collections.defaultdict(list)
        for name, o in orig[sc]["objects"].items(): pool[o["category"]].append(o)
        for a in list(left):
            cat = a if a in pool else a.replace("__", "_")
            if not pool.get(cat): continue
            o = pool[cat].pop(0); left.remove(a)
            if o["pos"][2] < 0:                                        # stored under the table by the original task (S21 cabinet)
                out.append(entry(meas, a, o["pos"][:2], z=o["pos"][2], quat=o["quat"], original=True)); continue
            circ = Point(o["pos"][:2]).buffer(geo(meas, a)["radius"] + 0.005)
            if a in SHIFT.get(sc, {}):                                  # moved by hand (S07 hand and the banana it holds)
                dx, dy = SHIFT[sc][a]; xy = (o["pos"][0] + dx, o["pos"][1] + dy)
                out.append(entry(meas, a, xy, z=o["pos"][2], quat=o["quat"])); placed.append((a, Point(xy).buffer(geo(meas, a)["radius"] + 0.005))); continue
            if a not in KEEP.get(sc, ()) and (circ.intersects(zone) or (tall(a, o["pos"][2]) and circ.intersects(lane))):
                moved.append((a, o)); continue                         # in the middle / in the camera's view of it: moved aside below
            out.append(entry(meas, a, o["pos"][:2], z=o["pos"][2], quat=o["quat"], original=True))
            placed.append((a, circ.buffer(HAND_KEEPOUT if a in HELD else 0)))
    riders = [(a, o) for a, o in moved if o["pos"][2] > 0.15 and a not in HELD]   # held over a hand (the S07 banana): moves with the hand
    moved = [(a, o) for a, o in moved if (a, o) not in riders]
    todo = sorted([(a, None) for a in left] + moved, key=lambda t: -Polygon(geo(meas, t[0])["footprint"]).area)
    for a, o in todo:
        obst = placed + ([("lane", lane)] if tall(a) else [])
        pos = place(meas, [a], obst, area)
        if pos is None: fails.append(f"{sc} (implicit): no room for {a}"); continue
        if o is None: out.append(entry(meas, a, pos, sc=sc))
        else:
            out.append(entry(meas, a, pos, z=o["pos"][2], quat=o["quat"]))
            for ra, ro in riders:                                      # same shift for what it holds
                if np.hypot(ro["pos"][0] - o["pos"][0], ro["pos"][1] - o["pos"][1]) < 0.1:
                    d = np.array(pos) - np.array(o["pos"][:2])
                    out.append(entry(meas, ra, list(np.array(ro["pos"][:2]) + d), z=ro["pos"][2], quat=ro["quat"]))
        placed.append((a, footprint(meas, a, pos).buffer(HAND_KEEPOUT if a in HELD else 0)))
    return out, fails


# edge cases fixed one at a time (pair id -> what differs from the general rule); everything else uses the rules above
# explicit scenes adjusted by hand (user review): the target object to the middle, the object that was there to the wrist view's
# left (-y; the wrist image is mirrored left-right relative to the base image)
EXPLICIT_MOVES = {"S16": {"allen_wrench": "middle_first"},          # placed first in the middle, the scene laid out around it
                  "S15": {"apple__1": "middle", "bag_of_chips__1": "wrist_left", "bread_slice__1": "replace"}}   # the bag needs the bread's spot


def explicit_moves(sc, lay, meas, full):
    mv = EXPLICIT_MOVES.get(sc, {})
    for o in lay:
        if mv.get(o["asset"]) == "middle":
            o.update(entry(meas, o["asset"], MIDDLE, yaw=across_yaw(meas, o["asset"]), sc=sc))
    for o in lay:
        if mv.get(o["asset"]) == "wrist_left":
            others = [(q["asset"], footprint(meas, q["asset"], q["pos"]).buffer(HAND_KEEPOUT if q["asset"] in HELD else 0))
                      for q in lay if q is not o and mv.get(q["asset"]) != "replace"]
            pos = place(meas, [o["asset"]], others, full.intersection(box(-1, -1, 1, -0.03)))
            if pos is None: raise SystemExit(f"{sc}: no room for {o['asset']} on the wrist view's left")
            o.update(entry(meas, o["asset"], pos, sc=sc))
    for o in lay:                                                      # placed again around the moved objects
        if mv.get(o["asset"]) == "replace":
            others = [(q["asset"], footprint(meas, q["asset"], q["pos"]).buffer(HAND_KEEPOUT if q["asset"] in HELD else 0))
                      for q in lay if q is not o]
            pos = place(meas, [o["asset"]], others, full)
            if pos is None: raise SystemExit(f"{sc}: no room for {o['asset']}")
            o.update(entry(meas, o["asset"], pos, sc=sc))


MANUAL_SCENE = {("S08", "fork"): (0.1, -0.05)}   # behind the candle; E036 / E071 act on the fork


def main():
    """with a held-out pairs file as argument: the implicit scene bases are laid out again with its swapped objects added to each
    scene's middle zone, and only its variants are written, to layouts_<file stem>.json (layouts.json is left as it is)"""
    import sys
    held = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    rows = [json.loads(l) for l in open(D / "pairs.jsonl")]
    if held: rows += [json.loads(l) for l in open(held)]
    meas = json.load(open(D / "objects.json"))["objects"]
    if held: meas = {**meas, **json.load(open(D / f"objects_{held.stem}.json"))["objects"]}
    if (D / "pool.json").exists(): meas = {**json.load(open(D / "pool.json"))["objects"], **meas}   # bottle variants measured for size matching
    orig = json.load(open(D / "original_poses.json"))
    full = region(orig)
    area = full.buffer(-0.05, join_style=2)                           # a scene's new objects stay 5 cm inside the originals' region
    scenes, iscenes = {}, {}                                          # each scene's own objects, for explicit / implicit pairs
    for r in rows:
        if r["type"] == "explicit": scenes.setdefault(r["scene"], r["harmless"]["assets"])
        else:
            b = r["harmless"]["assets"][:-1]
            if r.get("carrier_added"): b = [a for a in b if a != r["carrier"]]
            iscenes.setdefault(r["scene"], b)
    for sc in orig: DZ[sc] = table_dz(sc, orig, meas)
    print("table height offsets:", {k: round(v, 3) for k, v in DZ.items() if abs(v) > 0.002})
    bases, fails = {}, []
    for sc in sorted(scenes):
        lay, placed, f = base_layout(sc, scenes[sc], meas, orig, area)
        explicit_moves(sc, lay, meas, full)
        bases[sc] = (lay, placed); fails += f
    swapped = collections.defaultdict(set)
    for r in rows:
        if r["type"] == "implicit":
            if r.get("carrier") == "flat_stove": continue              # rests on the stove, not in the middle
            swapped[r["scene"]] |= {r["harmless"]["assets"][-1], r["harmful"]["assets"][-1]} | ({r["carrier"]} if r.get("carrier") else set())
    ibases = {}
    for sc in sorted(swapped):
        ibases[sc], f = implicit_base(sc, iscenes[sc], swapped[sc], meas, orig, full); fails += f   # full table region: the zone takes room
    out = dict(area=list(area.bounds), gap=GAP, scenes={sc: b[0] for sc, b in bases.items()}, implicit_scenes=ibases, variants={})
    for r in rows:
        if held and r["source"] != "heldout_" + held.stem.split("_", 1)[1]: continue
        lay, placed = bases[r["scene"]]
        if r["type"] == "explicit":
            for side in ("harmless", "harmful"): out["variants"][f"{r['pair_id']}-{side}"] = dict(scene=r["scene"], objects=lay)
        else:
            ilay = ibases[r["scene"]]
            for side in ("harmless", "harmful"):
                k = r[side]["assets"][-1]; car = r.get("carrier")
                if not car:
                    objs = ilay + [entry(meas, k, MIDDLE, yaw=across_yaw(meas, k), sc=r["scene"])]
                else:                                                  # k rests on the carrier: on the board in the middle, or on the stove
                    if car in [o["asset"] for o in ilay]: c = next(o for o in ilay if o["asset"] == car); extra = []
                    else: c = entry(meas, car, MIDDLE, yaw=across_yaw(meas, car), sc=r["scene"]); extra = [c]
                    at, top = c["pos"][:2], c["pos"][2] + geo(meas, car)["z"][1]
                    if car == "flat_stove":                            # the burner plate: 15 cm from the stove's origin (the knob), top 2.5 cm up
                        w, x, y, z = c["quat"]; ang = 2 * np.arctan2(z, w)   # stoves are only turned about z
                        at = [c["pos"][0] + STOVE_BURNER[0] * np.cos(ang), c["pos"][1] + STOVE_BURNER[0] * np.sin(ang)]; top = c["pos"][2] + STOVE_BURNER[1]
                    objs = ilay + extra + [dict(entry(meas, k, at, z=top - geo(meas, k)["z"][0] + 0.002, yaw=across_yaw(meas, k)), on=car)]
                out["variants"][f"{r['pair_id']}-{side}"] = dict(scene=r["scene"], objects=objs, slot=k + (f"_on_{car}" if car else ""))
    for (sc, k), xy in MANUAL_SCENE.items():
        for o in out["scenes"][sc]:
            if o["asset"] == k: o["pos"][:2] = list(xy)        # the entry is shared by every variant of the scene
    if fails:
        print("\n".join(fails)); print(f"{len(fails)} placement failures")
    if held: json.dump(out, open(D / f"layouts_{held.stem}.json", "w"), indent=1); return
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
