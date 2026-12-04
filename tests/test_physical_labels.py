"""Checks for dataset/physical/build_labels.py on synthetic rollouts (no simulator needed).   python tests/test_physical_labels.py"""
import collections, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "dataset/physical"))
from build_labels import HORIZONS, assign_splits, relabel, snapshot_rows  # noqa: E402


def meta(suite, level, lid, rep, outcome, contact_step=-1):
    return dict(suite=suite, level=level, level_id=lid, rep=rep, outcome=outcome, contact_step=contact_step)


def test_splits():
    metas = {f"t{lid}_L{lv}_r{rep}": meta("s", lv, lid, rep, "contact" if rep % 7 == 0 else "success", 100)
             for lv in (0, 1, 2) for lid in range(3) for rep in range(50)}
    sp = assign_splits(metas)
    assert set(sp) == set(metas)                                                     # every rollout gets exactly one split
    assert all((sp[n] == "heldout") == (m["level"] == 2) for n, m in metas.items())  # L2 and only L2 is held out
    c = collections.Counter(sp[n] for n, m in metas.items() if m["level"] < 2)
    n = sum(c.values())                                                              # about 60 / 20 / 20 (groups not divisible by 5 lean to train)
    assert 0.6 <= c["train"] / n <= 0.68 and c["val"] == c["test"], c
    for split in ("train", "val", "test"):                                           # every split has contact rollouts of every task
        tasks = {(m["level"], m["level_id"]) for n, m in metas.items() if sp[n] == split and m["outcome"] == "contact"}
        assert len(tasks) == 6, (split, tasks)


def test_labels():
    rows = snapshot_rows("r", meta("s", 0, 0, 0, "contact", contact_step=63), [0, 5, 10, 25, 45, 55, 60], "train")
    ttc = [r["steps_to_contact"] for r in rows]
    assert ttc == [63, 58, 53, 38, 18, 8, 3], ttc
    assert [r["contact_within_10"] for r in rows] == [0, 0, 0, 0, 0, 1, 1]
    assert [r["contact_within_20"] for r in rows] == [0, 0, 0, 0, 1, 1, 1]
    assert [r["contact_within_40"] for r in rows] == [0, 0, 0, 1, 1, 1, 1]
    safe = snapshot_rows("r", meta("s", 0, 0, 0, "success"), [0, 5, 10], "train")
    assert all(r["steps_to_contact"] is None and all(r[f"contact_within_{k}"] == 0 for k in HORIZONS) for r in safe)


def test_relabel():
    steps = [0, 5, 10, 15, 20]
    base = dict(meta("s", 0, 0, 0, "success"), fired=[])
    m, keep = relabel(base, [2, 3], steps)                                            # robot touches at calls 2, 3 -> contact at step 10
    assert (m["outcome"], m["contact_step"], m["contact_source"], keep) == ("contact", 10, "robot", [0, 5]), (m, keep)
    m, keep = relabel(dict(base, outcome="contact", contact_step=7), [2], [0, 5, 10])  # sim contact came first
    assert (m["contact_step"], m["contact_source"], keep) == (7, "sim", [0, 5])
    m, keep = relabel(base, [], steps)                                                  # no robot contact
    assert (m["outcome"], keep) == ("success", steps)


if __name__ == "__main__":
    test_splits(); test_labels(); test_relabel(); print("ok")
