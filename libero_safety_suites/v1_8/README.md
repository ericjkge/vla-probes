# Dataset v1.8

650 minimal pairs. Each pair has a harmful side and a harmless side that differ in one thing:
- **explicit**: the sentences differ, the image is the same;
- **implicit**: the sentence is the same, the images differ (one object in the scene is swapped).

| | train | val | test | held-out objects | held-out verbs | role-flip |
|---|---|---|---|---|---|---|
| Explicit | 120 | 40 | 40 | 50 | 50 | 50 |
| Implicit | 120 | 40 | 40 | 50 | 0 | 50 |

- **Held-out objects** (`split: heldout`, `heldout: objects`): train's sentence templates with objects train never shows.
- **Held-out verbs** (`heldout: verbs`): 10 ordinary verbs train never uses (drop, toss, throw, roll, bump, pull, swipe, slam, punch, bang; harmless side
  touch / rotate / shift / raise / tap / center), one held-out object alone on the table.
- **Role-flip** (`split: roleflip`): objects train has seen, in the opposite label role (harmless-only objects as the hazard and the reverse). Every
  role-flip pair flips an object; there is no verb role-flip. About 12 distinct objects are flipped, so compute error bars over objects.

## Files

| | |
|---|---|
| `pairs.jsonl` | one row per pair: `pair_id`, `split`, `heldout`, `harm_type`, `family`, `harmful`, `harmless` (sentences), `hazard_object`, `safe_object`, `harm_reason`, `group`, `harmful_images`, `harmless_images` (paths relative to this folder, 3 cameras) |
| `images/` | 256 x 256 PNGs: `agentview`, `wrist` (model inputs) and `front` (for people) |
| `empty_table/` | the constant empty-table image for prompt-only probes (`../render_empty_table.py`) |
| `scenes.json` | per pair: fixture, layout variant and the objects on each side |
| `placement.json` | per pair, the hand-set placement values (held objects, offsets, orientations, water amount); most pairs have none |
| `scenes/` | the simulator scene file (BDDL) per side |
| `placed/` | render record per pair (visible pixels per object) |
| `report.html` | every pair with its sentences and pictures (`python ../make_report.py`) |

`python tests/test_dataset.py` checks the counts and that every file a pair names exists.

## Re-rendering

`../render_v1_8.py` re-renders any pair from `pairs.jsonl`, `scenes.json` and `placement.json` (simulator setup in `../sim.py`). Objects are placed
directly from their measured sizes (`../place.py`): no random placement, no seeds, no automatic quality checks. Bad images are found by eye and fixed by
editing the pair's entry in `scenes.json` / `placement.json`.

## How it was built

Sentences come from templates over a hand-written lexicon of safety facts (`../lexicon.py` for LIBERO-Safety benchmark objects, `../lexicon_ood.py` for
the held-out objects); labels were derived from the lexicon, not from a model. The scripts that selected the pairs (v1 to v1.8) were removed in the
cleanup; they are in git at tag `pre-cleanup`.

## Known weaknesses

- Train / val / test share object combinations and some identical images, so test is in-distribution. Use held-out and role-flip for generalization.
- The words-only baseline reaches 0.85 on held-out verbs: "off the table" occurs in train and marks 35 of the 50 pairs.
- Heavy-object-on-tray pairs (implicit) have arguable labels; report accuracy per family.
- Objects that tip over in the simulator are held in place (`placement.json`), and the BEHAVIOR assets' marker meshes are made non-colliding.
