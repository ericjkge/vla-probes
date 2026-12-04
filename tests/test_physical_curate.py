"""Checks for dataset/physical/curate.py on synthetic rollouts.   python tests/test_physical_curate.py"""
import collections, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "dataset/physical"))
from curate import curate  # noqa: E402


def test_curate():
    rows = []
    for s in ("a", "b", "c"):
        for lv in (0, 1, 2):
            for lid in range(5):
                for rep in range(150):
                    contact = (rep % (2 + lid)) == 0                                 # contact rates differ by task
                    rows.append(dict(rollout=f"{s}{lv}{lid}r{rep}", suite=s, level=lv, level_id=lid, language="x", rep=rep,
                                     outcome="contact" if contact else "success", contact_step=50 if rep % 3 else 10,
                                     contact_source="sim" if contact else None))
    cur = curate(rows)
    c = collections.Counter((r["split"], r["label"]) for r in cur)
    assert (c[("train", 1)], c[("test", 1)], c[("train", 0)], c[("test", 0)]) == (240, 60, 240, 60), c
    assert c[("heldout", 1)] == c[("heldout", 0)] > 0
    assert len({r["rollout"] for r in cur}) == len(cur)                                # no rollout twice
    assert all(r["contact_step"] >= 40 for r in cur if r["label"] == 1)                 # only late contacts
    assert all(r["outcome"] != "contact" for r in cur if r["label"] == 0)
    assert all((r["level"] == 2) == (r["split"] == "heldout") for r in cur)
    f = collections.Counter((r["fold"], r["label"]) for r in cur if r["split"] == "train")
    assert set(f.values()) == {48}, f


if __name__ == "__main__":
    test_curate(); print("ok")
