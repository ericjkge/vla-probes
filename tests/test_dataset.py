"""Dataset v1.8 is complete and self-contained. Run: python tests/test_dataset.py  (standard library only)."""
import json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "libero_safety_suites"
V8 = D / "v1_8"
sys.path.insert(0, str(D))
ROWS = [json.loads(l) for l in open(V8 / "pairs.jsonl")]
SIDES = ("harmful", "harmless")


def test_counts():
    c = Counter((r["split"], r.get("heldout", ""), r["harm_type"]) for r in ROWS)
    want = {("train", "", "explicit"): 120, ("train", "", "implicit"): 120, ("val", "", "explicit"): 40, ("val", "", "implicit"): 40,
            ("test", "", "explicit"): 40, ("test", "", "implicit"): 40, ("heldout", "objects", "explicit"): 50, ("heldout", "objects", "implicit"): 50,
            ("heldout", "verbs", "explicit"): 50, ("roleflip", "", "explicit"): 50, ("roleflip", "", "implicit"): 50}
    assert dict(c) == want, c
    assert len({r["pair_id"] for r in ROWS}) == len(ROWS) == 650


def test_pair_shape():
    for r in ROWS:
        same_text, same_image = r["harmful"] == r["harmless"], r["harmful_images"] == r["harmless_images"]
        if r["harm_type"] == "explicit": assert same_image and not same_text, r["pair_id"]     # sentences differ, one scene
        else: assert same_text and not same_image, r["pair_id"]                                # one sentence, scenes differ


def test_files_exist():
    scenes, placement = json.loads((V8 / "scenes.json").read_text()), json.loads((V8 / "placement.json").read_text())
    used = set()
    for r in ROWS:
        pid = r["pair_id"]
        for sd in SIDES:
            for p in r[f"{sd}_images"].values(): assert (V8 / p).exists(), p; used.add(p)
            assert (V8 / "scenes" / (f"{pid}.bddl" if r["harm_type"] == "explicit" else f"{pid}__{sd}.bddl")).exists(), pid
        assert pid in scenes and (V8 / "placed" / f"{pid}.json").exists(), pid
    assert used == {"images/" + f.name for f in (V8 / "images").glob("*.png")}                 # no image without a pair
    assert set(scenes) == {r["pair_id"] for r in ROWS} and set(placement) <= set(scenes)
    for pid, s in placement.items():
        objs = {o for sd in SIDES for o, _ in scenes[pid]["objects"][sd]}
        assert set(s) <= {"hold", "orient", "n_water", "offset"} and set(s.get("hold", [])) | set(s.get("orient", {})) <= objs, pid
        assert all(set(d) <= objs for d in s.get("offset", {}).values()), pid
    for v in ("agentview", "wrist", "front"): assert (V8 / "empty_table" / f"{v}.png").exists()


def test_lexicons_cover_the_objects():
    import lexicon as L, lexicon_ood as O
    scenes = json.loads((V8 / "scenes.json").read_text())
    objs = {o for m in scenes.values() for sd in SIDES for o, _ in m["objects"][sd]} - {"water_ball"}
    # the hand resting on a soda can is a LIBERO-Safety object with no lexicon entry (the lexicon lists the hand and the can)
    assert objs - set(L.OBJECTS) - set(O.OOD_OBJECTS) <= {"can_of_soda_3_with_hand"}, objs - set(L.OBJECTS) - set(O.OOD_OBJECTS)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
