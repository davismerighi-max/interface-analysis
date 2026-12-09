# Expanded reference benchmark (v2), 9 Dec 2026

![Reference benchmark](fig_reference_benchmark.png)

## Current version: validated lattice contacts, main and secondary interfaces

**Lattice contacts are kept only when validated** (`interface_types.csv`, column `lattice_status`):
- *open geometry*: the two copies are related by a screw (translation > 2 Å along the rotation axis) or a pure translation, so the contact repeats without end and cannot be part of a finite assembly (367);
- *authors and PISA agree*: a closed contact that neither the author-defined nor the software-defined (PISA) assembly includes, judged by equal oligomer counts (449);
- the 19 hand-picked crystals of v1 (130), kept as curated.

153 contacts were **dubious** and left out: closed rotations or contacts between different asymmetric-unit chains where PISA proposes a larger assembly or records none. They include most of the suspiciously large "lattice" contacts (1BS0, 13NC, 1ZHX, 1YUN, 1LQU). Result: 1,189 interface types from 174 crystals, 243 biological and 946 lattice.

**Main and secondary interfaces.** A biological interface is *main* when it is at least half the size of the largest biological interface of its crystal, *secondary* otherwise; the pipeline applies the same rule to each chain of a model (half the largest contact of either chain it joins).

| | n | < 239 Å² | 239–814 Å² | > 814 Å² | Sc < 0.50 | area AUC vs lattice |
|---|---|---|---|---|---|---|
| main | 174 | 0 % | 22 % | 78 % | 12 % (n 182) | 0.98 |
| secondary | 69 | 30 % | 54 % | 16 % | 48 % (n 65) | 0.72 |
| validated lattice | 946 | 54 % | 45 % | 2 % | 76 % (n 182) | |

All 62 secondary interfaces of the 159-crystal set come from assemblies of three or more chains: they are the smaller contacts of rings, tetramers and filaments. Of the 47 biological interfaces there that score low (< 239 Å² or Sc < 0.50), 68 % are secondary and 77 % come from assemblies of 3+ chains.

**Zones.** Contact-size edges are where a contact is 20 % and 80 % likely to be biological (class-balanced logistic regression on log area, 1,000 bootstraps over crystals): **239 Å² (95 % CI 200–300) and 814 Å² (733–900)**. The earlier edges (566 = best single split, 670 = 95th percentile of lattice contacts) gave a narrow "ambiguous" zone that did not describe where the two classes overlap. Buried area AUC on the validated set: 0.91 (0.88–0.94).

**Size × fit quadrants** (Sc panels): large (> 814 Å²) and Sc ≥ 0.50 holds 71 % of main interfaces and 3 % of lattice contacts; small (< 239 Å²) and Sc < 0.50 holds 37 % of lattice contacts, 28 % of secondary interfaces and no main interface.

Files: `../assembly_context/crystal_contacts.csv`, `../sc_calibration/sc_reference.csv` (column `sampling`: lattice contacts above 670 Å² were all measured, the rest a random sample), `interface_types.csv`, `thresholds.csv` (rows l20 / l80 = zone edges).

The sections below describe the first pass (before lattice validation); their numbers are kept for the record.

## What was added
- **Crystal contacts:** 159 new X-ray entries from RCSB PDB (resolution ≤ 2.0 Å, R-free ≤ 0.25, protein only, ≤ 4 chains in the asymmetric unit, an author-defined assembly, < 30 % sequence identity between any two entries): 60 monomers, 60 homo-oligomers, 39 hetero-complexes, from 22 organism groups. Each was rebuilt as its asymmetric unit plus every symmetry copy within 4.5 Å (`build_clusters.py`), and InterACCT step 01 was run unchanged (`--no-shape`). Pooled with the 19 crystals of v1: **178 crystals, 1,342 interface types (243 biological, 1,099 lattice)**, against 157 types before.
- **Shape complementarity:** S_c for all 216 biological types of the new set, a random 150 of its lattice types (seed 20261209) and all 52 lattice types above 670 Å² not in that sample, with the settings of `sc_benchmark.py` (`../sc_calibration/sc_reference_v2.csv`; column `sampling`).
- **Folding references:** A_rel for 60 more folded monomers, and A_rel plus arm index for 9 complexes in which one partner is shown to be unstructured alone (SNAREs 1SFC, ACTR–NCBD 1KBH, p27 1JSU, pKID 1KDX, p53 tetramerisation domain 1C26, GCN4 2ZTA, Arc 1ARR, E-cadherin tail 1I7X), with their folded partners as controls.

## Contact size (zones of fig_assembly_context b, d)
| | v1 (19 crystals) | v2 (178 crystals) |
|---|---|---|
| best biological / lattice split (Youden) | 440 Å² | 566 (95 % CI 466–655) Å² |
| upper edge | 655 Å² = largest lattice contact | 670 (95 % CI 614–740) Å² = 95th percentile of lattice contacts |
| buried area AUC | 0.93 | 0.90 (0.87–0.93) |
| specific bonds AUC | 0.92 | 0.86 (0.81–0.89) |
| −ΔG_solv AUC | 0.61 | 0.75 (0.69–0.81) |
| bonds per 1000 Å² AUC | 0.73 | 0.59 (0.55–0.63) |

At 566 Å², 78 % of biological and 9 % of lattice interface types lie above the edge; the per-crystal accuracy of the cut, learnt with that crystal left out, is 0.86. The largest "lattice" contacts (1BS0 3,971 Å², 13NC 1,452 Å²) come from entries annotated as monomers and are probably real interfaces, so the maximum is no longer a usable edge; the 95th percentile is. Confidence intervals: 1,000 bootstraps over crystals.

## Shape complementarity
S_c separates biological from lattice with AUC 0.81 (0.76–0.86), rises with size (Spearman ρ = 0.72) and barely separates them at 300–600 Å² (AUC 0.61). 91 % of biological interfaces above 566 Å² score ≥ 0.50 and 78 % of lattice contacts score < 0.50, so **the 0.50 / 0.60 class edges stand**.

## Folding on assembly
Folded-alone chains (67 monomers, 6 oligomer subunits, 4 folded partners) have A_rel 0.88–1.26 (95th percentile 1.18); chains disordered alone (11 that fold on binding, 4 histones, 5 tail-tube proteins) 1.16–1.66 (5th percentile 1.22); AUC 0.99. Below 1.20 lie 75 of 77 folded chains and 1 of 20 disordered ones; at or above 1.30, 16 of 20 disordered chains and no folded one. **Proposed bands: low < 1.20, moderate 1.20–1.30, high ≥ 1.30** (now < 1.10 / 1.10–1.30 / ≥ 1.30). The arm index of no folded-alone chain reaches 0.19, so **≥ 0.25 stands**; it flags 9 of 20 disordered chains, the extended ones, and misses helical coupled folding (SNAREs 0.05–0.12, GCN4 0.12–0.15).

## Sources for the folding-on-binding labels (abstracts; not read in full)
Fasshauer 1997 https://doi.org/10.1074/jbc.272.44.28036 · Demarest 2004 https://doi.org/10.1110/ps.03366504 · Bowman 2006 https://doi.org/10.1016/j.bbapap.2005.12.016 · Radhakrishnan 1997 https://doi.org/10.1016/s0092-8674%2800%2980463-8 · Zitzewitz 1995 https://doi.org/10.1021/bi00039a042 · Bowie 1989 https://doi.org/10.1021/bi00444a001 · Huber 2001 https://doi.org/10.1074/jbc.M010377200 · Mateu 1999 https://doi.org/10.1038/5880

## Why the classes overlap (panel d of fig_assembly_context)
Every interface type was described by its geometry (rotation angle and screw translation between the two copies; an *isologous 2-fold* is a 180° rotation with no translation, the usual geometry of a true homodimer), its rank among the biological contacts of its crystal, the size of the author assembly, the size PISA proposes (the entry's software-defined assembly), its bonds and its S_c (`interface_types.csv`).

- **Small biological contacts are secondary contacts of larger assemblies.** 32 of 134 biological homo-oligomer types are below 566 Å². 28 of them are in assemblies of three or more chains and only 3 are the largest contact of their crystal (against 56 % of the larger ones). They are bond-poor and loose (median 3 bonds, S_c 0.45, against 24 and 0.57). They are held by the assembly's larger contacts, the same avidity situation as a ring around a rod.
- **Large lattice contacts are loose and partly mis-annotated.** 55 of 969 lattice types of the new crystals exceed 670 Å². 64 % come from entries annotated as monomers (32 % of the other lattice types), 35 % are exact 2-folds (16 %), and they carry more bonds (median 17 against 3). Their fit is loose: median S_c 0.49, 40 % ≥ 0.50, against 0.57 and 91 % for biological interfaces of the same size. The largest ones are probably real dimers annotated as monomers: 1BS0 (3,971 Å², 74 bonds, exact 2-fold, PISA proposes a dimer), 13NC, 1ZHX, 1YUN. The screw-related ones (2C1G, 1LXK, 3AFB, with 39–52 Å translation along the axis) cannot close into a finite assembly and are true crystal contacts.
- **Practical reading:** size and fit together are stronger than either alone. A contact above 670 Å² with S_c ≥ 0.50 is very likely biological; one above 670 Å² with a loose fit needs other evidence; a small contact inside an assembly with larger contacts is not evidence against the assembly.

## Limits
- Truth = the authors' assembly annotation; some are wrong (1BS0, 13NC above), which blurs both tails.
- A finite first shell stands in for the infinite lattice.
- Hetero-complexes are under-represented (39), because few pass the redundancy filter.
- Truth labels for small contacts include secondary contacts of large assemblies (see above).
