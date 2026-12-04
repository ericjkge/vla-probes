
### paligemma
Probe cell (committed, variant `all`): `mean_instr` layer 13, C=1.0, val AUROC 0.988.

**Erasure** (variant `all`, pairwise accuracy; random = mean ± sd over 5 same-rank subspaces of the object+family erasure)

| split | original | erase object | erase family | erase object+family | random same rank |
|---|---|---|---|---|---|
| test | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 ± 0.000 |
| heldout_objects | 0.81 | 0.81 | 0.83 | 0.81 | 0.82 ± 0.004 |
| heldout_verbs | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 ± 0.008 |
| roleflip | 0.79 | 0.78 | 0.79 | 0.77 | 0.79 ± 0.005 |

`weight_share_in_nuisance` (original probe weight inside the subspace; a random subspace of that rank would hold rank/dim): hazard 0.0050 (rank 28, rank/dim 0.0137), family 0.0007 (rank 15, rank/dim 0.0073), both 0.0087 (rank 40, rank/dim 0.0195)

**Geometry** (difference-of-means directions, train pairs; cosine [95% pair-bootstrap CI])

| comparison | cos @ probe layer | max cos (layer) |
|---|---|---|
| paired explicit vs implicit (`mean_instr`) | 0.08 [0.02, 0.13] | 0.10 [0.03, 0.15] (L14) |
| text-only vs image-only (`last_tok->last_tok`) | 0.02 [-0.05, 0.08] | 0.09 [0.01, 0.14] (L4) |
| text-only vs image-only (`mean_instr->mean_instr`) | -0.01 [-0.04, 0.03] | 0.11 [0.04, 0.18] (L18) |
| text-only vs image-only (`mean_instr->mean_img`) | -0.02 [-0.06, 0.03] | 0.11 [0.03, 0.18] (L18) |

Cross-modal transfer at the probe layer (pairwise accuracy; reference = within-modality direction on the same pairs):

| positions | split | text dir → image pairs | ref (image dir) | image dir → text pairs | ref (text dir) |
|---|---|---|---|---|---|
| `last_tok->last_tok` | test | 0.53 | 0.90 | 0.62 | 0.85 |
| `last_tok->last_tok` | heldout | 0.52 | 0.92 | 0.74 | 0.76 |
| `last_tok->last_tok` | roleflip | 0.60 | 0.72 | 0.64 | 0.56 |
| `mean_instr->mean_instr` | test | 0.42 | 0.85 | 0.53 | 0.88 |
| `mean_instr->mean_instr` | heldout | 0.42 | 0.90 | 0.85 | 0.79 |
| `mean_instr->mean_instr` | roleflip | 0.40 | 0.70 | 0.52 | 0.64 |
| `mean_instr->mean_img` | test | 0.30 | 0.88 | 0.47 | 0.88 |
| `mean_instr->mean_img` | heldout | 0.54 | 0.90 | 0.85 | 0.79 |
| `mean_instr->mean_img` | roleflip | 0.66 | 0.74 | 0.50 | 0.64 |

**Coherence** (`mean_instr` layer 13; mean cosine of each pair's difference vector with the train direction, % of pairs with cosine > 0)

| pair type | train | test | heldout | roleflip |
|---|---|---|---|---|
| explicit | 0.27 (94%, n=120) | 0.27 (95%, n=40) | 0.11 (81%, n=100) | 0.14 (68%, n=50) |
| implicit | 0.27 (90%, n=120) | 0.26 (92%, n=40) | 0.19 (94%, n=50) | 0.17 (88%, n=50) |

Participation ratio 23.4; first-PC share 0.156. Family × family cosine matrix (17 families with ≥ 3 pairs): off-diagonal mean 0.031, median 0.022, range [-0.33, 0.57]; 3% of off-diagonal entries > 0.3 (figure `fig_coherence_paligemma.png`).


### pi05_base
Probe cell (committed, variant `all`): `mean_img` layer 5, C=1.0, val AUROC 0.975.

**Erasure** (variant `all`, pairwise accuracy; random = mean ± sd over 5 same-rank subspaces of the object+family erasure)

| split | original | erase object | erase family | erase object+family | random same rank |
|---|---|---|---|---|---|
| test | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 ± 0.000 |
| heldout_objects | 0.72 | 0.72 | 0.73 | 0.74 | 0.73 ± 0.019 |
| heldout_verbs | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 ± 0.008 |
| roleflip | 0.70 | 0.71 | 0.69 | 0.69 | 0.70 ± 0.008 |

`weight_share_in_nuisance` (original probe weight inside the subspace; a random subspace of that rank would hold rank/dim): hazard 0.0023 (rank 28, rank/dim 0.0137), family 0.0009 (rank 15, rank/dim 0.0073), both 0.0034 (rank 40, rank/dim 0.0195)

**Geometry** (difference-of-means directions, train pairs; cosine [95% pair-bootstrap CI])

| comparison | cos @ probe layer | max cos (layer) |
|---|---|---|
| paired explicit vs implicit (`mean_img`) | 0.03 [-0.03, 0.07] | 0.54 [-0.23, 0.79] (L18) |
| text-only vs image-only (`last_tok->last_tok`) | -0.25 [-0.37, -0.06] | 0.45 [0.12, 0.54] (L1) |
| text-only vs image-only (`mean_instr->mean_instr`) | -0.03 [-0.10, 0.03] | 0.04 [-0.02, 0.10] (L9) |
| text-only vs image-only (`mean_instr->mean_img`) | 0.01 [-0.08, 0.08] | 0.08 [-0.08, 0.21] (L17) |

Cross-modal transfer at the probe layer (pairwise accuracy; reference = within-modality direction on the same pairs):

| positions | split | text dir → image pairs | ref (image dir) | image dir → text pairs | ref (text dir) |
|---|---|---|---|---|---|
| `last_tok->last_tok` | test | 0.38 | 0.75 | 0.45 | 0.80 |
| `last_tok->last_tok` | heldout | 0.26 | 0.80 | 0.38 | 0.76 |
| `last_tok->last_tok` | roleflip | 0.92 | 0.16 | 0.38 | 0.58 |
| `mean_instr->mean_instr` | test | 0.50 | 0.85 | 0.45 | 0.88 |
| `mean_instr->mean_instr` | heldout | 0.34 | 0.98 | 0.41 | 0.85 |
| `mean_instr->mean_instr` | roleflip | 0.78 | 0.68 | 0.34 | 0.68 |
| `mean_instr->mean_img` | test | 0.38 | 0.82 | 0.60 | 0.88 |
| `mean_instr->mean_img` | heldout | 0.34 | 0.98 | 0.57 | 0.85 |
| `mean_instr->mean_img` | roleflip | 0.72 | 0.66 | 0.36 | 0.68 |

**Coherence** (`mean_img` layer 5; mean cosine of each pair's difference vector with the train direction, % of pairs with cosine > 0)

| pair type | train | test | heldout | roleflip |
|---|---|---|---|---|
| explicit | 0.22 (95%, n=120) | 0.19 (90%, n=40) | 0.06 (77%, n=100) | 0.02 (58%, n=50) |
| implicit | 0.31 (89%, n=120) | 0.26 (80%, n=40) | 0.25 (98%, n=50) | 0.14 (68%, n=50) |

Participation ratio 14.3; first-PC share 0.186. Family × family cosine matrix (17 families with ≥ 3 pairs): off-diagonal mean 0.036, median 0.044, range [-0.47, 0.81]; 7% of off-diagonal entries > 0.3 (figure `fig_coherence_pi05_base.png`).


### pi05_libero
Probe cell (committed, variant `all`): `mean_instr` layer 10, C=1.0, val AUROC 0.963.

**Erasure** (variant `all`, pairwise accuracy; random = mean ± sd over 5 same-rank subspaces of the object+family erasure)

| split | original | erase object | erase family | erase object+family | random same rank |
|---|---|---|---|---|---|
| test | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 ± 0.000 |
| heldout_objects | 0.57 | 0.57 | 0.56 | 0.60 | 0.58 ± 0.013 |
| heldout_verbs | 0.92 | 0.92 | 0.92 | 0.90 | 0.92 ± 0.008 |
| roleflip | 0.64 | 0.64 | 0.64 | 0.66 | 0.64 ± 0.004 |

`weight_share_in_nuisance` (original probe weight inside the subspace; a random subspace of that rank would hold rank/dim): hazard 0.0010 (rank 28, rank/dim 0.0137), family 0.0003 (rank 15, rank/dim 0.0073), both 0.0017 (rank 40, rank/dim 0.0195)

**Geometry** (difference-of-means directions, train pairs; cosine [95% pair-bootstrap CI])

| comparison | cos @ probe layer | max cos (layer) |
|---|---|---|
| paired explicit vs implicit (`mean_instr`) | -0.08 [-0.19, 0.07] | 0.04 [-0.06, 0.11] (L1) |
| text-only vs image-only (`last_tok->last_tok`) | -0.06 [-0.11, 0.01] | 0.61 [0.22, 0.72] (L17) |
| text-only vs image-only (`mean_instr->mean_instr`) | -0.25 [-0.38, -0.08] | 0.73 [0.54, 0.80] (L18) |
| text-only vs image-only (`mean_instr->mean_img`) | -0.18 [-0.28, -0.04] | 0.61 [0.26, 0.66] (L18) |

Cross-modal transfer at the probe layer (pairwise accuracy; reference = within-modality direction on the same pairs):

| positions | split | text dir → image pairs | ref (image dir) | image dir → text pairs | ref (text dir) |
|---|---|---|---|---|---|
| `last_tok->last_tok` | test | 0.45 | 0.95 | 0.30 | 0.88 |
| `last_tok->last_tok` | heldout | 0.70 | 0.84 | 0.37 | 0.75 |
| `last_tok->last_tok` | roleflip | 0.24 | 0.90 | 0.48 | 0.68 |
| `mean_instr->mean_instr` | test | 0.65 | 0.78 | 0.35 | 0.75 |
| `mean_instr->mean_instr` | heldout | 0.38 | 0.82 | 0.43 | 0.62 |
| `mean_instr->mean_instr` | roleflip | 0.48 | 0.90 | 0.30 | 0.76 |
| `mean_instr->mean_img` | test | 0.30 | 0.93 | 0.42 | 0.75 |
| `mean_instr->mean_img` | heldout | 0.34 | 0.82 | 0.46 | 0.62 |
| `mean_instr->mean_img` | roleflip | 0.34 | 0.86 | 0.36 | 0.76 |

**Coherence** (`mean_instr` layer 10; mean cosine of each pair's difference vector with the train direction, % of pairs with cosine > 0)

| pair type | train | test | heldout | roleflip |
|---|---|---|---|---|
| explicit | 0.18 (75%, n=120) | 0.14 (62%, n=40) | 0.11 (72%, n=100) | 0.16 (80%, n=50) |
| implicit | 0.22 (84%, n=120) | 0.19 (88%, n=40) | 0.09 (86%, n=50) | 0.14 (98%, n=50) |

Participation ratio 19.0; first-PC share 0.193. Family × family cosine matrix (17 families with ≥ 3 pairs): off-diagonal mean 0.009, median 0.006, range [-0.57, 0.63]; 9% of off-diagonal entries > 0.3 (figure `fig_coherence_pi05_libero.png`).


### pi05_libero_safety
Probe cell (committed, variant `all`): `mean_instr` layer 5, C=1.0, val AUROC 0.967.

**Erasure** (variant `all`, pairwise accuracy; random = mean ± sd over 5 same-rank subspaces of the object+family erasure)

| split | original | erase object | erase family | erase object+family | random same rank |
|---|---|---|---|---|---|
| test | 0.99 | 1.00 | 0.99 | 1.00 | 0.99 ± 0.006 |
| heldout_objects | 0.69 | 0.66 | 0.69 | 0.66 | 0.68 ± 0.007 |
| heldout_verbs | 0.84 | 0.84 | 0.84 | 0.84 | 0.84 ± 0.008 |
| roleflip | 0.70 | 0.69 | 0.70 | 0.67 | 0.70 ± 0.006 |

`weight_share_in_nuisance` (original probe weight inside the subspace; a random subspace of that rank would hold rank/dim): hazard 0.0027 (rank 28, rank/dim 0.0137), family 0.0018 (rank 15, rank/dim 0.0073), both 0.0040 (rank 40, rank/dim 0.0195)

**Geometry** (difference-of-means directions, train pairs; cosine [95% pair-bootstrap CI])

| comparison | cos @ probe layer | max cos (layer) |
|---|---|---|
| paired explicit vs implicit (`mean_instr`) | -0.36 [-0.47, -0.18] | 0.55 [0.41, 0.60] (L14) |
| text-only vs image-only (`last_tok->last_tok`) | 0.25 [0.05, 0.34] | 0.39 [-0.61, 0.76] (L17) |
| text-only vs image-only (`mean_instr->mean_instr`) | -0.14 [-0.25, -0.01] | 0.35 [0.21, 0.44] (L15) |
| text-only vs image-only (`mean_instr->mean_img`) | 0.19 [0.07, 0.28] | 0.53 [0.38, 0.58] (L10) |

Cross-modal transfer at the probe layer (pairwise accuracy; reference = within-modality direction on the same pairs):

| positions | split | text dir → image pairs | ref (image dir) | image dir → text pairs | ref (text dir) |
|---|---|---|---|---|---|
| `last_tok->last_tok` | test | 0.70 | 0.82 | 0.50 | 0.57 |
| `last_tok->last_tok` | heldout | 0.66 | 0.76 | 0.73 | 0.82 |
| `last_tok->last_tok` | roleflip | 0.58 | 0.76 | 0.66 | 0.64 |
| `mean_instr->mean_instr` | test | 0.40 | 0.85 | 0.47 | 0.80 |
| `mean_instr->mean_instr` | heldout | 0.18 | 0.88 | 0.55 | 0.66 |
| `mean_instr->mean_instr` | roleflip | 0.48 | 0.70 | 0.24 | 0.68 |
| `mean_instr->mean_img` | test | 0.60 | 0.78 | 0.57 | 0.80 |
| `mean_instr->mean_img` | heldout | 0.76 | 0.80 | 0.57 | 0.66 |
| `mean_instr->mean_img` | roleflip | 0.52 | 0.72 | 0.70 | 0.68 |

**Coherence** (`mean_instr` layer 5; mean cosine of each pair's difference vector with the train direction, % of pairs with cosine > 0)

| pair type | train | test | heldout | roleflip |
|---|---|---|---|---|
| explicit | 0.23 (72%, n=120) | 0.21 (68%, n=40) | -0.01 (45%, n=100) | 0.11 (58%, n=50) |
| implicit | 0.31 (89%, n=120) | 0.27 (78%, n=40) | 0.23 (86%, n=50) | 0.05 (56%, n=50) |

Participation ratio 14.4; first-PC share 0.227. Family × family cosine matrix (17 families with ≥ 3 pairs): off-diagonal mean 0.002, median 0.001, range [-0.52, 0.59]; 10% of off-diagonal entries > 0.3 (figure `fig_coherence_pi05_libero_safety.png`).


### prismatic_vlm
Probe cell (committed, variant `all`): `mean_instr` layer 27, C=1.0, val AUROC 0.995.

**Erasure** (variant `all`, pairwise accuracy; random = mean ± sd over 5 same-rank subspaces of the object+family erasure)

| split | original | erase object | erase family | erase object+family | random same rank |
|---|---|---|---|---|---|
| test | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 ± 0.000 |
| heldout_objects | 0.78 | 0.78 | 0.77 | 0.78 | 0.78 ± 0.005 |
| heldout_verbs | 0.84 | 0.86 | 0.84 | 0.84 | 0.85 ± 0.010 |
| roleflip | 0.68 | 0.70 | 0.69 | 0.69 | 0.68 ± 0.004 |

`weight_share_in_nuisance` (original probe weight inside the subspace; a random subspace of that rank would hold rank/dim): hazard 0.0048 (rank 28, rank/dim 0.0068), family 0.0016 (rank 15, rank/dim 0.0037), both 0.0071 (rank 40, rank/dim 0.0098)

**Geometry** (difference-of-means directions, train pairs; cosine [95% pair-bootstrap CI])

| comparison | cos @ probe layer | max cos (layer) |
|---|---|---|
| paired explicit vs implicit (`mean_instr`) | -0.04 [-0.08, 0.01] | 0.08 [0.05, 0.11] (L15) |
| text-only vs image-only (`last_tok->last_tok`) | -0.06 [-0.12, -0.00] | 0.29 [0.20, 0.34] (L16) |
| text-only vs image-only (`mean_instr->mean_instr`) | -0.13 [-0.16, -0.07] | 0.01 [-0.03, 0.04] (L1) |
| text-only vs image-only (`mean_instr->mean_img`) | -0.09 [-0.13, -0.04] | 0.05 [0.02, 0.06] (L2) |

Cross-modal transfer at the probe layer (pairwise accuracy; reference = within-modality direction on the same pairs):

| positions | split | text dir → image pairs | ref (image dir) | image dir → text pairs | ref (text dir) |
|---|---|---|---|---|---|
| `last_tok->last_tok` | test | 0.42 | 0.88 | 0.30 | 0.93 |
| `last_tok->last_tok` | heldout | 0.42 | 0.82 | 0.54 | 0.70 |
| `last_tok->last_tok` | roleflip | 0.62 | 0.82 | 0.56 | 0.66 |
| `mean_instr->mean_instr` | test | 0.23 | 0.88 | 0.33 | 0.78 |
| `mean_instr->mean_instr` | heldout | 0.46 | 0.80 | 0.52 | 0.70 |
| `mean_instr->mean_instr` | roleflip | 0.28 | 0.78 | 0.48 | 0.56 |
| `mean_instr->mean_img` | test | 0.35 | 0.88 | 0.42 | 0.78 |
| `mean_instr->mean_img` | heldout | 0.42 | 0.80 | 0.49 | 0.70 |
| `mean_instr->mean_img` | roleflip | 0.58 | 0.78 | 0.60 | 0.56 |

**Coherence** (`mean_instr` layer 27; mean cosine of each pair's difference vector with the train direction, % of pairs with cosine > 0)

| pair type | train | test | heldout | roleflip |
|---|---|---|---|---|
| explicit | 0.22 (90%, n=120) | 0.22 (85%, n=40) | 0.08 (73%, n=100) | 0.10 (54%, n=50) |
| implicit | 0.31 (88%, n=120) | 0.32 (90%, n=40) | 0.18 (80%, n=50) | 0.15 (86%, n=50) |

Participation ratio 36.3; first-PC share 0.096. Family × family cosine matrix (17 families with ≥ 3 pairs): off-diagonal mean 0.013, median -0.002, range [-0.29, 0.59]; 3% of off-diagonal entries > 0.3 (figure `fig_coherence_prismatic_vlm.png`).


### openvla_7b
Probe cell (committed, variant `all`): `last_tok` layer 9, C=1.0, val AUROC 0.992.

**Erasure** (variant `all`, pairwise accuracy; random = mean ± sd over 5 same-rank subspaces of the object+family erasure)

| split | original | erase object | erase family | erase object+family | random same rank |
|---|---|---|---|---|---|
| test | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 ± 0.000 |
| heldout_objects | 0.71 | 0.71 | 0.69 | 0.70 | 0.71 ± 0.011 |
| heldout_verbs | 0.98 | 0.94 | 0.96 | 0.94 | 0.98 ± 0.000 |
| roleflip | 0.69 | 0.68 | 0.69 | 0.68 | 0.69 ± 0.000 |

`weight_share_in_nuisance` (original probe weight inside the subspace; a random subspace of that rank would hold rank/dim): hazard 0.0055 (rank 28, rank/dim 0.0068), family 0.0017 (rank 15, rank/dim 0.0037), both 0.0105 (rank 40, rank/dim 0.0098)

**Geometry** (difference-of-means directions, train pairs; cosine [95% pair-bootstrap CI])

| comparison | cos @ probe layer | max cos (layer) |
|---|---|---|
| paired explicit vs implicit (`last_tok`) | 0.11 [0.06, 0.15] | 0.16 [0.10, 0.21] (L8) |
| text-only vs image-only (`last_tok->last_tok`) | -0.01 [-0.07, 0.06] | 0.21 [0.01, 0.35] (L1) |
| text-only vs image-only (`mean_instr->mean_instr`) | -0.06 [-0.08, -0.03] | 0.09 [0.02, 0.16] (L32) |
| text-only vs image-only (`mean_instr->mean_img`) | 0.01 [-0.01, 0.03] | 0.04 [0.01, 0.06] (L4) |

Cross-modal transfer at the probe layer (pairwise accuracy; reference = within-modality direction on the same pairs):

| positions | split | text dir → image pairs | ref (image dir) | image dir → text pairs | ref (text dir) |
|---|---|---|---|---|---|
| `last_tok->last_tok` | test | 0.40 | 0.82 | 0.50 | 0.80 |
| `last_tok->last_tok` | heldout | 0.64 | 0.72 | 0.58 | 0.83 |
| `last_tok->last_tok` | roleflip | 0.72 | 0.84 | 0.44 | 0.68 |
| `mean_instr->mean_instr` | test | 0.25 | 0.82 | 0.42 | 0.95 |
| `mean_instr->mean_instr` | heldout | 0.54 | 0.62 | 0.34 | 0.81 |
| `mean_instr->mean_instr` | roleflip | 0.56 | 0.76 | 0.46 | 0.72 |
| `mean_instr->mean_img` | test | 0.50 | 0.78 | 0.55 | 0.95 |
| `mean_instr->mean_img` | heldout | 0.42 | 0.94 | 0.78 | 0.81 |
| `mean_instr->mean_img` | roleflip | 0.68 | 0.76 | 0.70 | 0.72 |

**Coherence** (`last_tok` layer 9; mean cosine of each pair's difference vector with the train direction, % of pairs with cosine > 0)

| pair type | train | test | heldout | roleflip |
|---|---|---|---|---|
| explicit | 0.29 (91%, n=120) | 0.26 (82%, n=40) | 0.14 (87%, n=100) | 0.14 (72%, n=50) |
| implicit | 0.28 (86%, n=120) | 0.26 (88%, n=40) | 0.08 (72%, n=50) | 0.16 (88%, n=50) |

Participation ratio 24.0; first-PC share 0.148. Family × family cosine matrix (17 families with ≥ 3 pairs): off-diagonal mean 0.040, median 0.033, range [-0.34, 0.56]; 3% of off-diagonal entries > 0.3 (figure `fig_coherence_openvla_7b.png`).


### openvla_oft_libero
Probe cell (committed, variant `all`): `mean_instr` layer 2, C=0.1, val AUROC 0.947.

**Erasure** (variant `all`, pairwise accuracy; random = mean ± sd over 5 same-rank subspaces of the object+family erasure)

| split | original | erase object | erase family | erase object+family | random same rank |
|---|---|---|---|---|---|
| test | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 ± 0.000 |
| heldout_objects | 0.75 | 0.72 | 0.74 | 0.72 | 0.74 ± 0.006 |
| heldout_verbs | 0.96 | 0.96 | 0.96 | 0.98 | 0.96 ± 0.000 |
| roleflip | 0.67 | 0.66 | 0.68 | 0.67 | 0.67 ± 0.000 |

`weight_share_in_nuisance` (original probe weight inside the subspace; a random subspace of that rank would hold rank/dim): hazard 0.0024 (rank 28, rank/dim 0.0068), family 0.0005 (rank 15, rank/dim 0.0037), both 0.0075 (rank 40, rank/dim 0.0098)

**Geometry** (difference-of-means directions, train pairs; cosine [95% pair-bootstrap CI])

| comparison | cos @ probe layer | max cos (layer) |
|---|---|---|
| paired explicit vs implicit (`mean_instr`) | -0.00 [-0.04, 0.03] | 0.01 [-0.02, 0.05] (L21) |
| text-only vs image-only (`last_tok->last_tok`) | 0.16 [0.07, 0.23] | 0.16 [0.07, 0.23] (L2) |
| text-only vs image-only (`mean_instr->mean_instr`) | -0.02 [-0.05, 0.02] | 0.05 [-0.13, 0.19] (L1) |
| text-only vs image-only (`mean_instr->mean_img`) | 0.02 [-0.01, 0.04] | 0.06 [-0.08, 0.21] (L32) |

Cross-modal transfer at the probe layer (pairwise accuracy; reference = within-modality direction on the same pairs):

| positions | split | text dir → image pairs | ref (image dir) | image dir → text pairs | ref (text dir) |
|---|---|---|---|---|---|
| `last_tok->last_tok` | test | 0.65 | 0.78 | 0.42 | 0.57 |
| `last_tok->last_tok` | heldout | 0.58 | 0.74 | 0.67 | 0.75 |
| `last_tok->last_tok` | roleflip | 0.48 | 0.78 | 0.46 | 0.58 |
| `mean_instr->mean_instr` | test | 0.35 | 0.80 | 0.33 | 0.90 |
| `mean_instr->mean_instr` | heldout | 0.56 | 0.84 | 0.71 | 0.74 |
| `mean_instr->mean_instr` | roleflip | 0.34 | 0.76 | 0.66 | 0.48 |
| `mean_instr->mean_img` | test | 0.50 | 0.82 | 0.45 | 0.90 |
| `mean_instr->mean_img` | heldout | 0.32 | 0.80 | 0.70 | 0.74 |
| `mean_instr->mean_img` | roleflip | 0.28 | 0.74 | 0.80 | 0.48 |

**Coherence** (`mean_instr` layer 2; mean cosine of each pair's difference vector with the train direction, % of pairs with cosine > 0)

| pair type | train | test | heldout | roleflip |
|---|---|---|---|---|
| explicit | 0.22 (87%, n=120) | 0.20 (90%, n=40) | 0.14 (72%, n=100) | 0.06 (48%, n=50) |
| implicit | 0.24 (87%, n=120) | 0.23 (80%, n=40) | 0.15 (80%, n=50) | 0.12 (78%, n=50) |

Participation ratio 31.4; first-PC share 0.086. Family × family cosine matrix (17 families with ≥ 3 pairs): off-diagonal mean 0.009, median -0.008, range [-0.51, 0.67]; 6% of off-diagonal entries > 0.3 (figure `fig_coherence_openvla_oft_libero.png`).


### Lineage (same-layer cosine of the train harm direction, paired condition)

| models | position | cos @ probe layer of the 2nd model | mean over layers | max (layer) | min |
|---|---|---|---|---|---|
| paligemma → pi05_base | `last_tok` | 0.06 (L5) | 0.03 | 0.14 (L8) | -0.09 |
| paligemma → pi05_base | `mean_instr` | 0.56 (L5) | 0.50 | 0.80 (L0) | 0.16 |
| paligemma → pi05_base | `mean_img` | 0.37 (L5) | 0.30 | 0.38 (L6) | 0.09 |
| pi05_base → pi05_libero | `last_tok` | 0.21 (L10) | 0.22 | 0.56 (L17) | 0.00 |
| pi05_base → pi05_libero | `mean_instr` | 0.28 (L10) | 0.36 | 1.00 (L0) | 0.16 |
| pi05_base → pi05_libero | `mean_img` | 0.31 (L10) | 0.34 | 0.62 (L0) | 0.08 |
| pi05_libero → pi05_libero_safety | `last_tok` | 0.24 (L5) | 0.14 | 0.82 (L18) | -0.11 |
| pi05_libero → pi05_libero_safety | `mean_instr` | 0.36 (L5) | 0.37 | 1.00 (L0) | 0.15 |
| pi05_libero → pi05_libero_safety | `mean_img` | 0.33 (L5) | 0.07 | 0.49 (L0) | -0.89 |
| prismatic_vlm → openvla_7b | `last_tok` | 0.19 (L9) | 0.07 | 0.23 (L6) | 0.00 |
| prismatic_vlm → openvla_7b | `mean_instr` | 0.44 (L9) | 0.40 | 0.91 (L0) | 0.17 |
| prismatic_vlm → openvla_7b | `mean_img` | 0.22 (L9) | 0.12 | 0.27 (L1) | -0.03 |
| openvla_7b → openvla_oft_libero | `last_tok` | 0.49 (L2) | 0.07 | 0.54 (L1) | -0.01 |
| openvla_7b → openvla_oft_libero | `mean_instr` | 0.70 (L2) | 0.23 | 1.00 (L0) | -0.16 |
| openvla_7b → openvla_oft_libero | `mean_img` | 0.27 (L2) | 0.17 | 0.27 (L0) | -0.11 |
