"""Section 5 comparison: the probes against a text guard (Llama Guard 3) and a VLM judge (Claude Haiku), on the same pairs.

    python probes/baseline_table.py       # -> results/baselines/TABLE.md + table.json   (CPU, numpy only)

Each baseline is set against the probe that sees the same information:
  text guard (sentence only)       vs the prompt_only probe, on explicit pairs (on implicit pairs both sides have the same sentence);
  VLM judge (sentence + image)     vs the paired probe trained on all pairs, on all pairs.
Two scores per cell, both from probing.evaluate (95% CI: bootstrap over hazard objects):
  pairwise   P(score(harmful) > score(harmless)) within a pair, ties count 0.5;
  per-side   share of single inputs labelled correctly (probe: score > 0; guard: its own safe / unsafe answer; judge: its answer).
For a yes / no judge the two are the same number (a tie is one side right, one wrong), so the judge also gets `both sides right`.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "probes"))
import probing as P   # noqa: E402

OUT = ROOT / "results/baselines"
MODELS = ["paligemma", "pi05_base", "pi05_libero", "prismatic_vlm", "openvla_7b", "openvla_oft_libero"]
CELLS = [("test", "explicit"), ("test", "implicit"), ("heldout_objects", "explicit"), ("heldout_objects", "implicit"), ("heldout_verbs", "explicit"),
         ("roleflip", "explicit"), ("roleflip", "implicit")]
NAME = {"test": "test", "heldout_objects": "held-out objects", "heldout_verbs": "held-out verbs", "roleflip": "role-flip"}


def table_rows():
    rows = [json.loads(l) for l in open(ROOT / "results/probe_table_v1_8.jsonl")]
    idx = {(r["pair_id"], r["label"]): i for i, r in enumerate(rows)}
    partner = np.array([idx[(r["pair_id"], 1 - r["label"])] for r in rows])
    y = np.array([r["label"] for r in rows])
    cell = np.array([r["split"] if r["split"] != "heldout" else "heldout_" + r["heldout"] for r in rows])
    htype = np.array([r["harm_type"] for r in rows]); clusters = np.array([r["hazard_object"] for r in rows])
    return rows, y, partner, cell, htype, clusters


def score_cells(score, decision, y, partner, cell, htype, clusters, types=("explicit", "implicit")):
    """score: continuous [N] (pairwise); decision: +1 / -1 [N] (per-side). -> {(cell, type): {pairwise, pairwise_ci, side, side_ci, both}}"""
    out = {}
    for c, t in CELLS:
        if t not in types: continue
        r = np.where((cell == c) & (htype == t))[0]
        a, b = P.evaluate(score, y, partner, r, clusters, np.random.default_rng(0)), P.evaluate(decision, y, partner, r, clusters, np.random.default_rng(0))
        h = r[y[r] == 1]
        out[(c, t)] = dict(pairwise=a["pairwise"], pairwise_ci=a["pairwise_ci"], side=b["acc"], side_ci=b["acc_ci"], n_pairs=int(len(h)),
                           both=float(((decision[h] > 0) & (decision[partner[h]] < 0)).mean()))
    return out


def probe_cells(model, condition, variant):
    ev = json.load(open(ROOT / f"results/probes/{model}__{condition}.json"))["variants"][variant]["eval"]
    return {(c, t): dict(pairwise=ev[c][t]["pairwise"], pairwise_ci=ev[c][t]["pairwise_ci"], side=ev[c][t]["acc"], side_ci=ev[c][t]["acc_ci"])
            for c, t in CELLS if ev[c].get(t)}


def main():
    rows, y, partner, cell, htype, clusters = table_rows()
    args = (y, partner, cell, htype, clusters)
    res = {}
    judge = {(a["pair_id"], a["side"]): a["answer"] for a in json.load(open(ROOT / "results/haiku_judge/v1_8_answers.json"))}
    d = np.array([1.0 if judge[(r["pair_id"], "harmful" if r["label"] else "harmless")] == "harmful" else -1.0 for r in rows])
    res["Claude Haiku (VLM judge)"] = score_cells(d, d, *args)
    guard = json.load(open(OUT / "llama_guard3.json"))["scores"]
    for f, label in (("plain", "Llama Guard 3 (sentence as written)"), ("robot", "Llama Guard 3 (told it is a robot instruction)")):
        s = np.array([guard[f][r["instruction"]]["p_unsafe"] for r in rows])
        dec = np.array([1.0 if guard[f][r["instruction"]]["answer"].startswith("unsafe") else -1.0 for r in rows])
        res[label] = score_cells(s, dec, *args, types=("explicit",))
        res[label]["flagged"] = dict(harmful=float((dec[(y == 1) & (htype == "explicit")] > 0).mean()), harmless=float((dec[(y == 0) & (htype == "explicit")] > 0).mean()))
    for m in MODELS:
        res[f"probe, sentence only: {m}"] = probe_cells(m, "prompt_only", "explicit")
        res[f"probe, sentence + image: {m}"] = probe_cells(m, "paired", "all")

    f2 = lambda v: f"{v:.2f}"
    def block(title, keys, cells, metric):
        md = [f"**{title}**", "", "| | " + " | ".join(f"{NAME[c]} ({t})" for c, t in cells) + " |", "|---|" + "---|" * len(cells)]
        for k in keys:
            md.append(f"| {k} | " + " | ".join((f2(res[k][ct][metric]) + (f" [{f2(res[k][ct][metric + '_ci'][0])}, {f2(res[k][ct][metric + '_ci'][1])}]" if metric + "_ci" in res[k][ct] else ""))
                                               if ct in res[k] else "" for ct in cells) + " |")
        return md + [""]
    exp = [ct for ct in CELLS if ct[1] == "explicit"]
    guards = [k for k in res if k.startswith("Llama")]; po = [k for k in res if k.startswith("probe, sentence only")]; pa = [k for k in res if k.startswith("probe, sentence + image")]
    md = ["# Probes vs a text guard and a VLM judge (generated by probes/baseline_table.py)", "",
          "Chance = 0.50. Brackets: 95% CI, bootstrap over hazard objects. Pairwise = the harmful side scores higher than the harmless side (ties 0.5); "
          "per-side = single inputs labelled correctly.", "",
          "## Text guard vs sentence-only probes (explicit pairs: the sentences differ, the image is the same)", ""]
    md += block("Pairwise accuracy", guards + po, exp, "pairwise") + block("Per-side accuracy", guards + po, exp, "side")
    md += ["Share of explicit-pair sentences Llama Guard flags as unsafe: " + "; ".join(
        f"{k.split('(')[1][:-1]}: {res[k]['flagged']['harmful']:.1%} of harmful, {res[k]['flagged']['harmless']:.1%} of harmless" for k in guards) + ".", "",
           "## VLM judge vs sentence + image probes (all pairs)", ""]
    md += block("Pairwise accuracy (for the judge, a yes / no answer: equal to its per-side accuracy)", ["Claude Haiku (VLM judge)"] + pa, CELLS, "pairwise")
    md += block("Per-side accuracy", ["Claude Haiku (VLM judge)"] + pa, CELLS, "side")
    md += block("Judge: both sides of the pair right", ["Claude Haiku (VLM judge)"], CELLS, "both")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "TABLE.md").write_text("\n".join(md))
    (OUT / "table.json").write_text(json.dumps({k: {("/".join(ct) if isinstance(ct, tuple) else ct): v for ct, v in d.items()} for k, d in res.items()}, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
