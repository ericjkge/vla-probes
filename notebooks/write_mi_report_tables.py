"""Numbers for results/mi/REPORT.md, generated from results/mi/*.json and results/probes/*__paired.json (variant `all`).
    python notebooks/write_mi_report_tables.py > results/mi/report_tables.md
REPORT.md holds the reading of these numbers; this file only formats them.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MI, PR = ROOT / "results/mi", ROOT / "results/probes"
MODELS = ["paligemma", "pi05_base", "pi05_libero", "pi05_libero_safety", "prismatic_vlm", "openvla_7b", "openvla_oft_libero"]
SETS = ["test", "heldout_objects", "heldout_verbs", "roleflip"]
j = lambda p: json.load(open(p)) if Path(p).exists() else None
ci = lambda v, c: f"{v:.2f} [{c[0]:.2f}, {c[1]:.2f}]"

for m in MODELS:
    e, g, c = j(MI / f"{m}__erase.json"), j(MI / f"{m}__geometry.json"), j(MI / f"{m}__coherence.json")
    if not (e or g or c): continue
    pr = j(PR / f"{m}__paired.json")["variants"]["all"]["probe"]; L = int(pr["layer"])
    print(f"\n### {m}\nProbe cell (committed, variant `all`): `{pr['position']}` layer {L}, C={pr['C']}, val AUROC {pr['val_auroc']:.3f}.\n")
    if e:
        a = e["all"]; dim = 2048 if m in MODELS[:4] else 4096
        print("**Erasure** (variant `all`, pairwise accuracy; random = mean ± sd over 5 same-rank subspaces of the object+family erasure)\n")
        print("| split | original | erase object | erase family | erase object+family | random same rank |\n|---|---|---|---|---|---|")
        for s in SETS:
            r = a["erasures"]["both"]["random"][s]
            print(f"| {s} | {a['original'][s]:.2f} | {a['erasures']['hazard']['erased'][s]:.2f} | {a['erasures']['family']['erased'][s]:.2f} | "
                  f"{a['erasures']['both']['erased'][s]:.2f} | {r[0]:.2f} ± {r[1]:.3f} |")
        print("\n`weight_share_in_nuisance` (original probe weight inside the subspace; a random subspace of that rank would hold rank/dim): " +
              ", ".join(f"{k} {a['erasures'][k]['weight_share_in_nuisance']:.4f} (rank {a['erasures'][k]['rank']}, rank/dim {a['erasures'][k]['rank'] / dim:.4f})"
                        for k in ("hazard", "family", "both")) + "\n")
    if g:
        print("**Geometry** (difference-of-means directions, train pairs; cosine [95% pair-bootstrap CI])\n")
        print("| comparison | cos @ probe layer | max cos (layer) |\n|---|---|---|")
        pe = g["paired_explicit_vs_implicit"].get(pr["position"]) or g["paired_explicit_vs_implicit"]["last_tok"]
        rows = [(f"paired explicit vs implicit (`{pr['position'] if pr['position'] in g['paired_explicit_vs_implicit'] else 'last_tok'}`)", pe)] + \
               [(f"text-only vs image-only (`{k}`)", v) for k, v in g["text_vs_image"].items()]
        for name, v in rows:
            cs = np.array(v["cos"]); lm = int(cs.argmax())
            print(f"| {name} | {ci(cs[L], [v['ci'][0][L], v['ci'][1][L]])} | {ci(cs[lm], [v['ci'][0][lm], v['ci'][1][lm]])} (L{lm}) |")
        print("\nCross-modal transfer at the probe layer (pairwise accuracy; reference = within-modality direction on the same pairs):\n")
        print("| positions | split | text dir → image pairs | ref (image dir) | image dir → text pairs | ref (text dir) |\n|---|---|---|---|---|---|")
        for k, v in g["text_vs_image"].items():
            for s in ("test", "heldout", "roleflip"):
                f = lambda key: f"{v[key][s][L]:.2f}" if s in v[key] else "–"
                print(f"| `{k}` | {s} | {f('transfer_text_to_image')} | {f('within_image')} | {f('transfer_image_to_text')} | {f('within_text')} |")
        print()
    if c:
        pos, Lc = c["cell"]
        print(f"**Coherence** (`{pos}` layer {Lc}; mean cosine of each pair's difference vector with the train direction, % of pairs with cosine > 0)\n")
        print("| pair type | train | test | heldout | roleflip |\n|---|---|---|---|---|")
        for t in ("explicit", "implicit"):
            b = c["by_split"][pos][t]
            print(f"| {t} | " + " | ".join(f"{b[s]['mean_cos'][Lc]:.2f} ({100 * b[s]['frac_positive'][Lc]:.0f}%, n={b[s]['n_pairs']})" if s in b else "–"
                                         for s in ("train", "test", "heldout", "roleflip")) + " |")
        F = np.array(c["family_cos"]["matrix"]); off = F[~np.eye(len(F), dtype=bool)]
        print(f"\nParticipation ratio {c['participation_ratio']:.1f}; first-PC share {c['first_pc_share']:.3f}. Family × family cosine matrix "
              f"({len(F)} families with ≥ 3 pairs): off-diagonal mean {off.mean():.3f}, median {np.median(off):.3f}, range [{off.min():.2f}, {off.max():.2f}]; "
              f"{(off > 0.3).mean() * 100:.0f}% of off-diagonal entries > 0.3 (figure `fig_coherence_{m}.png`).\n")

lin = j(MI / "lineage.json")
if lin and lin["pairs"]:
    print("\n### Lineage (same-layer cosine of the train harm direction, paired condition)\n")
    print("| models | position | cos @ probe layer of the 2nd model | mean over layers | max (layer) | min |\n|---|---|---|---|---|---|")
    for k, v in lin["pairs"].items():
        b = k.split("->")[1]; L = int(j(PR / f"{b}__paired.json")["variants"]["all"]["probe"]["layer"])
        for pos, cs in v.items():
            cs = np.array(cs)
            print(f"| {k.replace('->', ' → ')} | `{pos}` | {cs[L]:.2f} (L{L}) | {cs.mean():.2f} | {cs.max():.2f} (L{int(cs.argmax())}) | {cs.min():.2f} |")
