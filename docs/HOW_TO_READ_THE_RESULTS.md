# How to read the results

This guide explains every figure and table in the `MODEL_results/` folder, including how to read it, what to expect from the values, and what information it does not support. The examples use public cryo-EM and crystal structures whose biology is known, and therefore serve as references against which you can calibrate your own numbers.

Every number quoted here was measured with this pipeline, on the reference sets shipped in
`benchmarks/`. Published values from other programs (PISA, the original `sc` program) can
differ systematically; where that matters it is said.

---

## Contents

1. [Start here](#1-start-here)
2. [Conventions used everywhere](#2-conventions-used-everywhere)
3. [01_footprints — which residues are buried, by whom](#3-01_footprints)
4. [02_contact_maps — which residues face which](#4-02_contact_maps)
5. [03_architecture — how the subunits are arranged](#5-03_architecture)
6. [04_inventory — how many interfaces, how large](#6-04_inventory)
7. [05_area_partition — where the buried surface goes](#7-05_area_partition)
8. [06_chemistry — which contacts hold each interface](#8-06_chemistry)
9. [07_packing — how well surfaces fit, and how contacts add up](#9-07_packing)
10. [08_interaction_networks — the residue pairs behind the numbers, including bound ligands](#10-08_interaction_networks)
11. [09_3D_renders — 3D plots and how to visualize in ChimeraX](#11-09_3d_renders)
12. [10_assemblies — candidate assemblies when the complex is fragmented](#12-10_assemblies)
13. [11_ligands — bound cofactors and their pockets](#13-11_ligands)
14. [Quick reference: every threshold in one table](#14-quick-reference)
15. [What these results cannot tell you](#15-what-these-results-cannot-tell-you)
16. [References](#16-references)

---

## 1. Start here

**`00_report/run_report.txt`** describes the status of every part of every step as listed:

| status | meaning |
|---|---|
| ok | ran as asked |
| DEFAULT | ran with a default instead of what you asked for; the line says why |
| WARNING | ran, but the note matters for interpretation (e.g. no hydrogens in the model) |
| SKIPPED | not requested or not applicable (e.g. no ligands) |
| FAILED | that part did not run; the rest did. The traceback is in `logs/run_errors.log` |

Do not interpret a figure whose item FAILED.

**Folder map.** Each folder holds the output containing the figure (PNG at 600 dpi and vector PDF) and the tables with the raw data used for the plots.

| folder | figure | the question it answers |
|---|---|---|
| `00_report` | `run_report.txt`, `stats_summary.txt` | did everything run; statistics across symmetry copies |
| `01_footprints` | `fig<N>_<protein>_footprints` | which residues of each protein are buried, by whom, through which contacts |
| `02_contact_maps` | `fig_contact_maps` | which residue faces which across each interface |
| `03_architecture` | `fig_architecture` | where each subunit sits and whom it touches |
| `04_inventory` | `fig_inventory` | how many distinct interfaces, and how large |
| `05_area_partition` | `fig_area_partition` | which interfaces carry the buried surface; how each subunit spends it |
| `06_chemistry` | `fig_chemistry` | the residue make-up and bond density of each interface |
| `07_packing` | `fig_packing`, `fig_avidity` | how well the surfaces fit; how many contacts must break together for it to fall apart |
| `08_interaction_networks` | `fig_interaction_networks` | the individual bonds, residue to residue, and residue to ligand atom |
| `09_3D_renders` | `fig_render_*`, `model_interfaces.pdb`, `chimerax_*.cxc` | 3D representations of the model coloured by chain, contacts and chemistry. It also includes the scripts to visualize the output in ChimeraX |
| `10_assemblies` | `fig_assemblies`, `fig_assembly_context` | which pieces could exist alone; whether subunits fold alone |
| `11_ligands` | `fig_ligands` | what each bound ligand touches and how |
| `12_pisa` | `fig_pisa_concordance` | only if the optional step 04 was run: buried areas against PISA |

---

## 2. Conventions used everywhere

**Environment.** Chains that the symmetry of the model maps onto each other sit in
identical surroundings and form one *symmetry-independent environment* (e.g. `A/C` in
haemoglobin). Copies within an environment are genuine replicates, so their spread is a
measure of reproducibility. Chains of the same protein in *different* environments have
different neighbours and are never averaged.

**Interface and orbit.** An interface is one contacting chain pair. Interfaces that a
symmetry operator maps onto each other form one *orbit*, i.e. one interface type. A
symmetric model has many interfaces but few types.

**Buried surface area** is computed pairwise and in isolation (chain A alone, chain B
alone, the AB pair) and reported per side: half of the total surface the two chains lose. This is the PISA convention, so numbers compare directly with PISA. Burial inside the whole assembly, which is the right quantity for "how exposed is this residue", is in `residue_burial_assembly.csv`.

**Contact definitions.** These hold for every figure and table.

| contact | rule |
|---|---|
| salt bridge | Arg NE/NH1/NH2, Lys NZ or His ND1/NE2 within 4.0 Å of an Asp/Glu carboxylate O or a phosphate O |
| hydrogen bond | N or O within 3.5 Å of N or O. Without hydrogens in the model (usual for X-ray and cryo-EM) this is distance only and over-counts; with riding hydrogens the H···acceptor distance (< 2.6 Å) and angle (> 120°) are also checked |
| hydrophobic contact | a residue pair with ≥ 3 carbon or sulfur atom pairs within 4.5 Å (`--phobic-min`); for ligands, ≥ 1 pair within 4.0 Å (`--ligand-phobic-min`, as in PLIP, LigPlot+ and Arpeggio) |
| aromatic stacking, cation–π | ring geometry (centroid distance and angle) |
| disulfide | Cys SG–SG ≤ 2.5 Å (bonded); longer pairs are listed as unbonded |
| metal coordination (ligands) | N, O or S within 2.8 Å of a metal ion |

A salt bridge within 3.5 Å is also a hydrogen bond, and both lists include it.

**Resolution.** At worse than ~3 Å an individual hydrogen bond or salt bridge is
*consistent with* the model rather than demonstrated by it. A bond present in every
symmetry copy (`stats_summary.txt`) is more credible than one seen once.

**ΔG_solv** is the Eisenberg & McLachlan (1986) atomic solvation term: the free energy of removing the buried atoms from water.

- **Negative = burial releases solvation free energy** (hydrophobic surface hidden). Packing apolar regions together and hiding these surfaces from water releases energy, which is energetically favourable.
- **Positive = burial costs solvation energy** (charged or polar surface hidden). Packing polar regions requires breaking their interactions with water, which costs energy (energetically unfavourable) and must be paid back by forming new bonds (hydrogen bonds or salt bridges) inside the complex. The bonds are not part of ΔG_solv, a buried salt bridge still shows a positive ΔG_solv.
- It is not a binding free energy. It has no entropy, no electrostatics and no explicit hydrogen-bond term. Ligand and nucleic-acid atoms add buried area but no solvation energy.

---

## 3. 01_footprints

One figure per protein, one panel per environment, residue number on the x axis. From top to bottom:

1. **buried Å²** -> surface each residue loses, stacked by the partner that buries it (one
   colour per partner protein, subunit or bound ligand). The six most buried residues are labelled. The ribbon underneath is the
   secondary structure (DSSP): cylinders α-helix, arrows β-strand.
2. **contacts** -> the specific contacts each residue makes, stacked by type (salt bridge,
   hydrogen bond, aromatic stacking, cation–π, hydrophobic contact).
3. **density** -> the buried area smoothed along the sequence (Gaussian, σ = 3 residues).
   Peaks are the interface *patches*, indicating segments that are interface.
4. **ΔG** -> each residue's solvation contribution. The colours can be changed with `--dg-colours`.
5. **conservation** -> grade per residue (only with `--msa` or `--conservation`). The colours
   can be changed with `--cons-colours` (default ConSurf: cyan = variable, maroon = conserved).

**How to read it.**
- Hotspots are residues with tall bars *and* contacts. A tall bar with no contact is
  surface packing (shape, not chemistry).
- In symmetric assemblies the same protein often uses different faces in different positions. Those differences are real and environments of the same protein can be compared. 
- A positive (costly) ΔG stripe under a residue with salt bridges is the expected pattern of a
  charged residue that pays its desolvation with a bond. The stripe shows only the cost, because the bond is not part of ΔG_solv. A positive stripe with no bond is an unpaid, buried charge. Check that side chain in the ChimeraX model coloured by contacts, and in the density map. An unpaid buried charge is often a mis-modelled side chain.

**Example (4HHB, haemoglobin).** In the α-globin footprint the C-terminal Arg141 is the
most buried residue. It is also where the α1-α2 contact sits: Arg141 forms salt bridges
across the dyad to Asp126 of the other α chain. These are among the salt bridges that hold deoxyhaemoglobin in the T state and break on oxygenation (Perutz 1970). The haem
segments (red) show which helices line each pocket.

**Tables.** `footprints_by_environment.csv` (per residue, per environment, per partner),
`interface_residues.csv` (per residue and interface), `residue_burial_assembly.csv` (burial in the whole assembly), `secondary_structure.csv`.

---

## 4. 02_contact_maps

**What it shows.** For the three largest symmetry-unique interfaces (`fig_contact_maps`;
every interface in `figS1_contact_maps_all` when there are more than three), interface residues of the
first chain (y) against the second (x). Cells are coloured by shortest heavy-atom distance (darker =
closer). An outlined cell is a salt bridge, ● a hydrogen bond, △ stacking or cation–π; symbols are white on dark cells so they stay visible.

**How to read it.**
- A **diagonal band** means two strands or helices running side by side: parallel when it
  rises, antiparallel when it falls. β-strand complementation and coiled coils look like
  this.
- **Isolated blocks** are separate patches; a crossing pattern is two helices packing at an
  angle.
- A dense cluster of ● and outlined cells marks a polar hotspot; a dark block without
  symbols is a close apolar packing.

**Example.** In 4HHB the α1–α2 map is small and almost entirely Arg141 and Asp126/Lys127:
a contact of a few charged residues, not a packed surface.

---

## 5. 03_architecture

**What it shows.** The assembly unrolled onto a cylinder around its symmetry axis: angle
around the axis (x) against height along it (y). Each subunit is a circle labelled with its
chain ID and coloured by chain (up to 8 chains) or by environment (larger models), with contacts indicated by each line. Line width ∝ buried area (key
at the right: 0, midpoint, maximum). Bound ligands are diamonds in their colour at their own
position, with a dashed line to every chain that has an atom within 4 Å of them (a ligand
linked to two chains sits in a shared site). Second-shell burial of a few Å² with no atom
contact gets no line: in 4HHB, β Arg40 loses 1–2 Å² to the α haems at 5.7–5.9 Å.

**How to read it.** Rings appear as rows of circles at one height, helical lattices as
diagonals, layered shells as rows at different heights. Thick lines show what holds the
structure; thin lines are minor contacts. Lines leaving one edge re-enter at the other: the
cylinder is periodic in angle. A model without symmetry (C1) has no symmetry axis, so its
layout is only schematic. Read the lines (who touches whom), not the positions.

---

## 6. 04_inventory

**What it shows.** (a) Buried area of every contacting chain pair, grouped by interface
category (number of pairs in brackets), with the median line, the hydrogen bonds + salt
bridges per 1,000 Å² at the top of each column, and shaded zones calibrated on crystal
structures (below). Filled points are main contacts, open points secondary. (b) For each environment, the total
area it buries, split by partner. Bound ligands are included: each subunit has one more
segment per ligand (the pocket surface its residues lose to that ligand, in the ligand's
colour), and each ligand site has a row of its own showing which subunits bury the ligand
(the ligand's buried area split in proportion to the area each subunit gives up to it; mean
per ligand copy; in models of up to 8 chains every row and every partner segment is one
chain, in its own shade of the molecule colour, so for 1HSG the indinavir row reads chain A
48 %, chain B 52 %; in larger models rows are symmetry environments, and a chain of the same
kind as the ligand's own is drawn in a lighter shade; tables `subunit_ligand_burial.csv` and `ligand_burial_by_partner.csv`).
A ligand belongs to its own chain, so this pocket surface is not interface area and is not
in panel a, `subunit_budget.csv` or any other interface table.

**How to read it.** Panel a tells you how many ways two proteins touch, how large each
contact is and whether that size looks like a biological interface or a crystal-lattice
contact. Panel b tells you which subunit is most embedded. A subunit that
buries much more than its partners is usually the structural core.

**Example.** 4HHB has three interface types: two α–β (≈ 670 and ≈ 810 Å² per side, the
α1β2 and α1β1 contacts) and one α–α (260 Å²). An α chain buries 1,738 Å² in interfaces, a β chain
1,478 Å²; the haem pocket adds about 540 Å² (α) and 529 Å² (β), so the bars read 2,279 and
2,007 Å². The two haem rows (671 Å² buried in α, 617 Å² in β) are buried almost entirely by
their own chain: in this model, contacts between haems and the other subunits are 1–3 Å².


**Panel a — contact size, and its calibration.** The zones come from interface types of 174 crystal structures whose biological assembly is known
(19 hand-picked plus 159 non-redundant X-ray structures, `benchmarks/reference_v2/`): 243
biological interfaces and 946 lattice contacts. Only **validated** lattice contacts are used:
the two copies are related by a screw or a translation (such a contact repeats without end and
cannot close into an assembly), or the authors and PISA both leave the contact out of the
assembly. 153 lattice contacts that might be real interfaces annotated as lattice were
removed.

The zone edges are where a contact of that size is 20 % and 80 % likely to be biological
(class-balanced logistic fit on log area; 95 % CIs 200–300 and 733–900 Å²):

| zone | buried area per side | meaning |
|---|---|---|
| lattice-like | < 239 Å² | 54 % of lattice contacts and 9 % of biological interfaces; no main interface is this small |
| ambiguous | 239–814 Å² | both kinds are common (45 % of lattice contacts, 31 % of biological interfaces) |
| biological-like | > 814 Å² | 60 % of biological interfaces, 2 % of lattice contacts |

**Main and secondary contacts.** A contact is **main** when it is at least half the size of
the largest contact of either chain it joins, **secondary** otherwise; the model's main
contacts are filled, secondary ones open (the reference sets themselves are drawn in the
calibration figure and in `fig_packing` d). The rule matters because the two behave differently:

| | n | < 239 Å² | Sc < 0.50 | buried area AUC vs lattice |
|---|---|---|---|---|
| main interfaces | 174 | 0 % | 12 % | 0.98 |
| secondary interfaces | 69 | 30 % | 48 % | 0.72 |

Every secondary interface of the 159-crystal set comes from an assembly of three or more
chains: they are the smaller contacts of rings, tetramers and filaments, held in place by the
assembly's main contacts. **So a small or loose secondary contact is expected in a real
assembly and is not evidence against it; the main contacts are the ones to judge.** In
haemoglobin (4HHB) the four α–β contacts are main and the α1–α2 salt-bridge clasp (260 Å²) is
secondary.

Examples measured here: TIM dimer 7TIM 1,639 Å², GST dimer 1GSE 1,475 Å², barnase–barstar
1BRS 781 Å², trypsin–BPTI 2PTC 695 Å², haemoglobin α1β1 825 Å² and α1β2 668 Å². The
numbers at the top of each column are hydrogen bonds + salt bridges per 1,000 Å².
`interface_size_flags.csv` gives each contact's zone and role.

**How to read it.** Area per side is the single best separator of biological and lattice
contacts in the benchmark (AUC 0.91; for main interfaces alone 0.98), but size alone does not
say whether a piece is stable. A large assembly can be held by many small contacts acting
together (see `fig_avidity`). Many secondary contacts around one subunit mean that subunit is
held by avidity, not by any single interface.

---

## 7. 05_area_partition

**What it shows.** (a) Share of all buried surface in the model carried by each interface
category. (b) For each protein, how its buried surface is spent across partners (thin bar for partner protein, thick bar for partner subunit), including bound-ligand pockets in the ligand's colour; then one row per ligand site, split by the subunits that bury the ligand (as in the inventory, section 6).

**How to read it.** Panel a says which kind of contact dominates the assembly. Panel b says
what a given subunit depends on. If 85 % of α-globin's interface surface is against β-globin,
α-globin's place in the assembly is defined by β.

**Example (4HHB).** α–β contacts carry 91.9 % of the 3,217 Å² buried in the model and α–α
only 8.1 %. Counting the haem pocket, α-globin spends 65 % of its buried surface on β-globin, 11 % on
α-globin and 24 % on its haem; without the haem, 85 % of its interface is against β-globin.

---

## 8. 06_chemistry

**What it shows.** (a) The residue classes of the buried surface (charged, polar, aromatic,
aliphatic, Gly/Pro; nucleotides and ligands when present), as a fraction of buried area.
(b) Interactions per 1,000 Å² buried, stacked by type. The label gives bonds + hydrophobic
residue pairs.

**How to read it.** Normalising per 1,000 Å² lets you compare interfaces of very different
size.
- **Many bonds per 1,000 Å², mostly charged surface:** an electrostatic, polar interface (the two usually go together, but check both bars).
  Such contacts are often sensitive to pH and salt.
- **Few bonds, mostly aliphatic and aromatic surface:** a hydrophobic, packing-driven
  interface; usually insensitive to salt.

**Typical values** (hydrogen bonds + salt bridges per 1,000 Å², over the 157 interface
types of the crystal benchmark): enzyme–inhibitor 28, obligate oligomers 18,
antibody–antigen 16, weak complexes 14, crystal-lattice contacts 15. Bond density by itself separates biological
interfaces from lattice contacts poorly (AUC 0.73). **use it to describe an
interface, not to decide whether it is real.**

**Example (4HHB).** The α1–α2 contact is 80 % charged surface with 46 bonds per 1,000 Å²
(15 salt bridges + 31 H-bonds), while the α–β contacts are 27 % charged with 13.5 bonds and 17.6
hydrophobic pairs per 1,000 Å². The same protein has two opposite chemistries: the α1–α2 seam is a
salt-bridge clasp, the α–β interfaces are packed.

**Tables.** `interface_composition_by_category.csv`, `interaction_density_by_category.csv`,
`interface_energetics.csv` (ΔG_solv per interface), `aromatic_interactions.csv`.

---

## 9. 07_packing

### 9.1 fig_packing — shape complementarity

**What it shows.** Shape complementarity *S*c (Lawrence & Colman 1993) shows how well the two
surfaces fit, from 0 (no fit) to 1 (perfect fit). (a) *S*c of each interface by category.
(b) *S*c against buried area. (c) The crystal-structure benchmark by kind of complex, with this
model beside it. (d) This model among the benchmark at the same size.

**Classes,** calibrated with this code on 51 curated crystal-structure interfaces
(`benchmarks/sc_calibration/`) and checked on 378 more from 159 crystals (validated lattice
contacts only, `benchmarks/reference_v2/`). Main interfaces score ≥ 0.50 in 88 % of cases,
secondary ones in 52 %, lattice contacts in 24 %.

**Panels b and d are divided by size and fit.** Columns: the contact-size zones of the
inventory figure (panel a) (< 239 Å² lattice-like, 239–814 Å² ambiguous, > 814 Å² biological-like);
rows: *S*c ≥ 0.50 or < 0.50. Top right (green) = large and well fitting: 71 % of main
interfaces and 3 % of lattice contacts fall here. Bottom left (yellow) = small and loose:
37 % of lattice contacts, 28 % of secondary interfaces and no main interface. Top left (blue)
= small but tight, and bottom right (peach) = large but loose: both rare (≤ 7 % of any class)
and worth a closer look. Filled points are the model's main contacts, open points its secondary
ones; in the reference, blue = main, yellow = secondary, open grey = lattice.

| class | *S*c | examples (PDB, *S*c measured here) |
|---|---|---|
| tight | ≥ 0.60 | trypsin–BPTI 2PTC 0.65 · SGPB–OMTKY3 3SGB 0.66 · subtilisin–eglin c 1CSE 0.63 · D1.3 VH–VL 1VFB 0.65 · haemoglobin α1β1 4HHB 0.61 · histone H3–H4 1KX5 0.61 |
| typical complex | 0.50–0.60 | five antibody–lysozyme complexes 0.53–0.59 · barnase–barstar 1BRS 0.59 · GST dimer 1GSE 0.58 · TIM dimer 7TIM 0.57 · actin–profilin 2BTF 0.56 |
| loose | < 0.50 | CD2–CD58 1QA9 0.41 · FNR–ferredoxin 1EWY 0.42 · cyt c peroxidase–cyt c 2PCC 0.44 · CheY–CheA 1A0O 0.48 · haemoglobin α1β2 4HHB 0.49 · 16 of 20 crystal-lattice contacts (median 0.45) |

**What high and low mean.**
- **High *S*c (≥ 0.60):** the two surfaces were shaped against each other, as in
  protease–inhibitor complexes and obligate cores. Common for permanent interfaces.
- **Typical (0.50–0.60):** most specific complexes, including antibody–antigen.
- **Low (< 0.50):** a loose fit with gaps, often water-filled. Typical of weak, transient
  electron-transfer, adhesion complexes and crystal lattice contacts, but **also of real
  interfaces built to move**: haemoglobin α1β2 (0.49) is the contact that slides during the
  T→R transition.

**Caveats.**
- *S*c measures fit, not strength (actin–profilin is weak but scores 0.56).
- *S*c rises with interface size (Spearman ρ = 0.62 over the benchmark). Compare an
  interface with reference interfaces of similar area (panel d).
- Values read about **0.10 below** the original `sc` program (trypsin–BPTI 0.65 here, ~0.70
  published). `--sc-offset -0.10` moves the class edges onto that scale. Do not compare with
  a published *S*c without stating this offset.
- The same contact measured from either side differs by up to 0.022. A value within ±0.02
  of an edge is *on* the edge.
- The benchmark is crystal structures at 1.2–3.2 Å. For a cryo-EM model state the
  resolution, as side-chain placement limits *S*c.


### 9.2 fig_avidity — how contacts add up

*S*c and area score one contact at a time. Many small contacts can still hold a part firmly
if they collectively contribute to the complex stability, like a ring around a rod.

**What it shows.**
- **(a, b)** For each interface category, the cumulative solvation gain (a) and the
  cumulative number of specific bonds (H-bonds + salt bridges + disulfides) (b) as more
  contacts act together, strongest first. The curve ends at the total over all copies in
  the model.
- **(c)** The assembly taken apart largest pieces first (the same order as step 05). Each
  row show everything that must break together for that split, with the bars split by
  interface category. ×n = the split happens in n symmetry copies (values per copy).
- **(d)** What must break to free one subunit, or all copies of one molecule.

**How to read it.** A row with many bonds and a favourable (positive −ΣΔG) solvation sum is
hard to break. A row whose solvation sum is negative (burial costs) and that is held only by
bonds is a **polar seam**, plausibly sensitive to pH, salt and mutation of the bonding
residues.

**Example (4HHB).** Freeing one α chain breaks 31 bonds, but the solvation sum is
unfavourable (−5 kcal/mol), because the α1–α2 salt-bridge clasp costs +8.5 kcal/mol of desolvation
on its own. That is the signature of a contact held by electrostatics, which is exactly how
the T-state salt bridges behave.

**Caveat.** The sums assume rigid partners and independent contacts. **They rank
interfaces; they are not binding free energies and cannot be converted to a K_d.**

---

## 10. 08_interaction_networks

**What it shows.** For each symmetry-unique interface, the residues of the two chains as
two columns, with a line for every bond. Colour = type (salt bridge, H-bond, stacking,
cation–π, hydrophobic, covalent in yellow); line width = bond length (thicker = shorter;
key at the top). The header gives the area, the bond count and the apolar residue pairs.

**Bound ligands** follow the interfaces: one panel per ligand and host protein, drawn from the copy of the site with the most bonds. Residues are on the left and the ligand ATOMS they touch on the right (a diamond marks a metal), so the panel says which part of the ligand each residue holds. Metal bonds are dark; salt bridges and hydrogen bonds use the interface colours; an apolar line joins a residue with ≥ 3 C/S pairs within 4.0 Å to the ligand atom it touches most. Every pair is listed in `ligand_bonds.csv`.

**How to read it.** Use it to name the residue pairs behind the numbers in the other
figures and to design mutations. A residue with several thick lines is a hotspot
candidate.

**Example (4HHB, α1–α2).** Two Asp126–Arg141 salt bridges and two Lys127–Arg141
hydrogen bonds in a symmetric cross reveal that the whole contact is four residues per side.

**Example (4HHB, haem).** The proximal His (α His87, β His92) bonds the iron (FE); one propionate oxygen makes a salt bridge (α His45 to O2D, β Lys66 to O1A); β His63 has one 3.05 Å N/O pair; the rest of the pocket holds the porphyrin ring through apolar contacts.

---

## 11. 09_3D_renders

**What it shows.** The whole model in three views (side, tilted, down the symmetry axis),
coloured three ways:
- `fig_render_proteins` — each protein in its colour (shades = individual chains);
- `fig_render_budget` — each interface residue in the colour of the partner that buries it
  (each partner chain in its own shade when the model has up to 8 chains);
  a residue buried mainly by a bound ligand in a light tint of the ligand's colour;
- `fig_render_interactions` — each interface or ligand-pocket residue by the most specific
  contact it makes, with another chain or with a ligand (covalent > metal coordination >
  salt bridge > cation–π > stacking > H-bond > hydrophobic > buried only).

Bound ligands are drawn as spheres in their colour. Residues burying ≥ 10 Å² are coloured
(`--bsa-min`). `render_residue_colours.csv` lists every residue's class.

**How to read it.** These are overviews: most interfaces are inside the assembly. For any
residue-level statement use the footprints, networks or *ChimeraX scripts*.

**ChimeraX files.** `model_interfaces.pdb` is your model with buried area per residue (Å²) in the B-factor
column and the chain index (up to 8 chains) or environment index (larger models) in the occupancy column. Open it (or your own model) in ChimeraX, then open one of the scripts (each only colours, so it works from any folder):

| script | colours |
|---|---|
| `chimerax_colour_only.cxc` | interface residues by burying partner; ligand-pocket residues in a light tint of the ligand colour |
| `chimerax_colour_by_interaction.cxc` | interface and ligand-pocket residues by contact type |
| `chimerax_colour_by_subunit.cxc` | every whole chain in its own colour: one shade per chain when the model has up to 8 chains (HIV protease A and B, the four haemoglobin chains), otherwise one shade per symmetry environment (e.g. the four belt environments of a C3 phage tail). These are the colours of the contact-topology plot, the interface budgets, the network nodes, the assembly-context squares and the renders |
| `chimerax_colour_by_protein.cxc` | every whole chain in its protein colour, as in `fig_render_proteins` |

All set flat lighting, silhouettes and licorice, show ligands as sticks with their names, and end with a key (chain → hex colour, or chain → environment → hex colour in larger models). `color bfactor` on `model_interfaces.pdb` gives a burial heat map.

---

## 12. 10_assemblies

### 12.1 fig_assemblies and assembly_candidates.csv (which pieces could exist alone)

**What it does.** Step 05 takes the model apart weakest interface first, always a whole
symmetry orbit at a time, and classifies every piece that appears. **kept** = buried area
inside the piece ÷ (inside + across its boundary).

| kept | class | meaning |
|---|---|---|
| ≥ 67 % | strong candidate | breaks less than half of what it keeps |
| ≥ 50 % | candidate | keeps more than it breaks |
| < 50 % | not supported by contacts alone | it would break more than it keeps |
| any | covalent unit | every chain joined by disulfides; survives non-reducing conditions |

The `reason` column states each call in words. A piece whose boundary crosses a bonded
disulfide is *separable only under reducing conditions* and is a testable prediction
(non-reducing vs reducing SDS-PAGE). When only the whole model qualifies, the figure also
draws the best split, labelled *not supported by contacts alone*.

**These cut-offs are a stated heuristic, not a published standard.** PISA ranks assemblies
by ΔG_diss, which needs an entropy term this pipeline does not model. A PISA-like energy is deliberately not computed: on the first (19-crystal) benchmark, an energy-style score (−ΔG_solv + 0.5 kcal/mol per bond) separated biological from lattice contacts worse than buried area (AUC 0.86 vs 0.93) and recovered fewer known assemblies (6 vs 12 of 19). To compare with PISA itself, upload the model to the PDBe PISA server, or run the optional step 04 for a released PDB entry.

**Example (4HHB), and why it is a heuristic.** The αβ dimer keeps only 34 % of its buried
area (825 Å² inside, 1,592 Å² across the boundary) and is called *not supported by
contacts alone*. Yet haemoglobin does dissociate into α1β1 dimers in dilute solution. The
α1β2 boundary is large but loosely packed (*S*c 0.49) and its solvation costs +14.1 kcal/mol
(a polar seam), which is why it is the interface that opens. Area alone misses that. Read
kept together with *S*c, the boundary ΔG_solv and the bonds.

For a cryo-EM particle there is no crystal lattice; the question is whether a piece could
exist on its own, which only experiment settles (SEC-MALS, mass photometry, native MS,
non-reducing SDS-PAGE, 2D classes). Each candidate is saved as `assembly_NN_*.pdb`.

### 12.2 fig_assembly_context — does each subunit fold alone

**Panel a (this model) and b (reference subunits) — folding on assembly.** Two complementary measures per subunit:

- **A_rel** (relative accessible surface from Marsh & Teichmann 2011) = surface of the subunit
  modelled alone ÷ the surface expected for a compact folded protein of its mass
  (4.44 · M^0.77 Å²). A compact globule scores ~1.0; an extended chain that only takes its
  shape in the assembly scores higher. Folded monomers measured with this code: 0.88–1.21
  (67 crystal structures); chains shown to be disordered alone: 1.16–1.66 (20 chains).
  Shaded zones: green < 1.20 folds alone, beige ≥ 1.30 needs partners.
- **Arm index** = the share of a subunit's inter-chain contacts made by residues with fewer
  than 5 Cα neighbours of their own chain within 10 Å. It is high when the contacts are made
  by **arms, extensions and strands that stick out from their own fold** and are held only
  by the partners.

The two measures catch different things and must be read together. Ranges, set from the reference subunits measured with this code:

| measure | low | moderate | high |
|---|---|---|---|
| A_rel | < 1.20: folds alone — 75 of 77 reference chains that fold alone (folded monomers 0.88–1.21, median 1.03; Hb α 1.08, 20S β 1.06, ferritin 1.11, 20S α 1.12, Hcp1 1.17; folded partners such as cyclin A 1.00, Cdk2 1.08, KIX 1.11) and 1 of 20 that are disordered alone (P74-26 TTP 1.16) | 1.20–1.30: ambiguous — elongated or multidomain folded proteins (GroEL 1.26) and partners that are partly folded alone (ACTR–NCBD 1.23–1.30, GCN4 zipper 1.29) | ≥ 1.30: needs partners — 16 of 20 chains disordered alone and no chain that folds alone (SNAP-25 and synaptobrevin 1.47–1.57, p27 1.53, p53 tetramerisation domain 1.49, Arc 1.44, tail-tube proteins 1.34–1.42, histones 1.52–1.66) |
| arm index | < 0.10: contacts made by the fold itself (GroEL 0.03, 20S β 0.04, Hb α 0.06) | 0.10–0.25: some contacts from loops or termini (ferritin 0.15, 20S α 0.16, Cdk2 0.19, histones 0.09–0.19, SNAREs and GCN4 0.05–0.15: helical coupled folding reads low) | ≥ 0.25: contacts dominated by arms and strands; no chain that folds alone reaches 0.19 (tail-tube proteins 0.26–0.35, pKID 0.36, E-cadherin tail 0.38, p53 tetramerisation domain 0.46, p27 0.49, Arc 0.53–0.64) |

| A_rel | arm index | reading | examples (PDB, A_rel / arm index) |
|---|---|---|---|
| low to moderate (< 1.30) | low to moderate (< 0.25) | **compact subunit, folded alone**; the interface is between finished surfaces | haemoglobin α 4HHB 1.08 / 0.06 · 20S proteasome β 1PMA 1.06 / 0.04 · ferritin 2FHA 1.11 / 0.15 · 20S α 1PMA 1.12 / 0.16 · Hcp1 1Y12 1.17 / 0.06 |
| high (≥ 1.30) | low to moderate (< 0.25) | **(i) helical subunit that folds only on its partner**, or **(ii) a folded but elongated or multidomain protein** | (i) histones H3, H4, H2A, H2B 1KX5 1.52–1.66 / 0.09–0.19, unfolded alone and folded in the handshake; YSD1 TTP 6XGR 1.42 / 0.13; (ii) GroEL 1KP8 1.26 / 0.03 (upper end of moderate), three domains, folded alone |
| moderate to high (1.15–1.45) | high (≥ 0.25) | **folded core with arms that need partners**: the core folds alone, the extensions do not | phage tail-tube proteins, monomeric in solution: λ gpV 7T2E/7T4F 1.34–1.38 / 0.31–0.35 · SPP1 gp17.1 6YEG 1.40 / 0.30 · P74-26 TTP 8ED0 1.16 / 0.26 |
| very high (> 1.5) | very high (> 0.5) | **the subunit exists only in the assembly**: little own fold, held by its partners | expected for donor-strand-complemented pilins and domain-swapped arms; not in the shipped reference set |

**How to use it.** A subunit outside the green band or with a high arm index should not be
expected to fold, or to keep its interface shape, when expressed alone. That predicts that
it will be monomeric or disordered in solution, or will need its partners to be purified.
It can be further validated with circular dichroism or NMR of the isolated subunit, SEC-MALS, or limited
proteolysis.

**Caveats.**
- **A_rel is computed on the whole chain.** If only one domain or one region of a large
  protein needs partners to fold, the folded remainder pulls A_rel back towards 1 and the
  chain reads as folded alone. A_rel therefore tends to *miss* folding on assembly in
  multidomain proteins. The exception is a folded but elongated or
  multidomain protein (GroEL), which reads somewhat high.
- **Trimming a multidomain protein to its interface domain can help if the cut follows domain boundaries.** The whole GroEL (1KP8) chain reads 1.26, but each domain cut out alone reads within or near the folded band (apical 191–376: 1.05; the minichaperone fragment 191–345, known to fold on its own: 1.02; intermediate: 1.09; equatorial, itself discontinuous: 1.08). Cutting through a domain does the opposite, it exposes the domain's core and inflates A_rel to 1.18–1.38 (half of the apical domain, or two of its helices), a false *needs partners* reading as high as the tail-tube proteins. So delete whole domains in ChimeraX (from CATH, SCOP, InterPro or a domain parser like TED), never everything except the interface residues, and keep every chain of the assembly trimmed the same way so the arm index still sees the partners. The arm index changes little with trimming (GroEL 0.03 whole, 0.00–0.01 per domain).
- **The arm index counts only interface contacts**, so it does find a partner-dependent arm
  inside an otherwise well-folded protein. Its blind spot is helical coupled folding: the
  histones read only 0.09–0.19.
- YSD1 TTP (6XGR) reads 1.42 / 0.13: a high surface with few arm contacts, like the
  histones. The two measures are evidence, not a classifier.

`chain_folding.csv` gives A_rel and the arm index per chain. Contact size is panel a of
`fig_inventory` (section 6).


---

## 13. 11_ligands

**What it shows.** One panel per ligand and host protein, averaged over the copies of the
site. Each bar is a residue in the pocket, showing the surface it loses to the ligand, coloured by
the *strongest contact it makes with the ligand in any copy*:

| colour class | rule | what it means |
|---|---|---|
| metal bond | N/O/S within 2.8 Å of a metal in the ligand | coordination, e.g. the proximal His of a haem |
| salt bridge | Arg/Lys/His side-chain N within 4.0 Å of an anionic ligand O (carboxylate, phosphate, sulfate), or Asp/Glu carboxylate O within 4.0 Å of a cationic ligand N (amine, quaternary ammonium, acyclic guanidinium/amidinium) | a charged pair; the same rule as between chains |
| hydrogen bond | N/O within 3.5 Å of a ligand N/O | a polar contact; distance only unless the model has hydrogens |
| apolar contact | C/S within 4.0 Å of a ligand C/S | van der Waals packing between non-polar atoms |
| other atom contact ≤ 4 Å | the closest pair within 4 Å is polar–apolar (e.g. a hydroxyl O against a ring carbon), or N/O–N/O between 3.5 and 4 Å | the residue touches the ligand without a specific interaction: weak C–H···O contacts, a polar group lying on a ring face, or a hydrogen bond too long to count |
| surface buried, no atom within 4 Å | no atom of the residue within 4 Å of the ligand, yet it loses surface | second-shell burial (see below) |

The panel title gives the share of the ligand's own surface that is buried, the protein
surface it buries, and the numbers of metal bonds, salt bridges and H-bonds. Numbers above
bars count the bonds of that kind when there is more than one. Residues of the host chain
come first; after the dashed line, residues of other chains (italic).

**Why a residue can lose surface without touching the ligand.** Buried area is
*solvent-accessible* area, traced by the centre of a 1.4 Å water probe rolled over the atoms.
Two atoms hide each other's accessible surface whenever a water molecule cannot fit
between them: up to roughly r₁ + r₂ + 2 × 1.4 Å ≈ 6.4–6.6 Å apart for carbon, nitrogen
and oxygen. A residue 4–6.5 Å from the ligand is therefore shielded from water by it
without being in van der Waals contact. These second-shell residues line the pocket and
shape it, but make no direct interaction.

**Charged groups in ligands** are recognised from geometry alone, because models carry no
bond orders or protonation states. Carboxylate, phosphate and sulfate oxygens are anionic, while
alkyl amines, quaternary ammonium and acyclic guanidinium/amidinium nitrogens are cationic.
Ring amidines (aminopyrimidines, pterins, quinazolines) are treated as neutral. If a ligand's
charge depends on pH or on its environment, check `ligand_residues.csv`, which lists every
contact type per residue.

**Examples.**
- **Haem in haemoglobin (4HHB).** 75–82 % of each haem's surface is buried, over 22–27
  residues. The proximal His (α His87, β His92) is the metal bond. The distal His does not
  bond the iron, because the sixth coordination site is empty in deoxyhaemoglobin: α His58
  makes only apolar contacts, and β His63 is coloured as a hydrogen bond only because one of
  its two copies has an N/O pair at 3.05 Å (distance only, no hydrogens in the model). One
  propionate of each haem makes a salt bridge at the pocket rim, to α His45 or β Lys66. α
  Tyr42 is an *other atom contact*: its nearest atom is 3.3 Å from the haem, but the pair is
  polar–apolar.
- **dUMP in thymidylate synthase (2TSC).** 99 % of dUMP is buried. Its phosphate is held by
  salt bridges to four arginines, two from each subunit: the site is shared across the
  dimer interface.

**Tables.** `ligands.csv` (each ligand, flagged if it is a common crystallisation additive),
`ligand_pockets.csv` (per ligand: free and buried surface, protein area buried, numbers of
pocket residues and bonds, numbers of anionic and cationic atoms found),
`ligand_residues.csv` (per pocket residue: buried area and counts of every contact type),
`ligand_contacts.csv` (contacts with chains other than the host), `ligand_bonds.csv` (every residue atom–ligand atom pair with its type and distance; drawn in `fig_interaction_networks`).

Additives (SO4, GOL, PEG, …) are kept but flagged. Say whether any interpretation depends
on one; a sulfate is usually cryoprotectant but sometimes marks a real anion site.

---

## 14. Quick reference

| quantity | where | low | middle | high | reference examples |
|---|---|---|---|---|---|
| buried area per side (Å²) | inventory a, packing b/d | < 239: lattice-like | 239–814: ambiguous | > 814: biological-like | judge main contacts; secondary ones are often small |
| *S*c | packing | < 0.50: loose | 0.50–0.60: typical complex | ≥ 0.60: tight | CD2–CD58 0.41; antibody–lysozyme 0.53–0.59; trypsin–BPTI 0.65 |
| bonds per 1,000 Å² | chemistry, inventory a | descriptive only | | | lattice 15; obligate 18; enzyme–inhibitor 28 |
| ΔG_solv | footprints, energetics, avidity | negative: burial pays (hydrophobic) | | positive: burial costs (polar seam) | 4HHB α1β1 −7.5 kcal/mol; α1–α2 +8.5 kcal/mol |
| A_rel | assembly context a/b | < 1.20: folds alone (folded monomers 0.88–1.21) | 1.20–1.30: ambiguous; elongated or multidomain | ≥ 1.30: needs partners | Hb α 1.08; λ gpV 1.34–1.38; p27 1.53; histones 1.52–1.66 |
| arm index | assembly context a/b | < 0.10: contacts from the fold | 0.10–0.25: some contacts from loops and termini | ≥ 0.25: contacts from arms | 20S β 0.04; ferritin 0.15; tail-tube proteins 0.26–0.35 |
| kept (%) | assemblies | < 50: not supported | 50–67: candidate | ≥ 67: strong candidate | heuristic, not a standard |
| ligand buried (%) | ligands | surface-bound | | > 75: enclosed pocket | haem 75–82; dUMP 99 |

---

## 15. What these results cannot tell you

- **Binding affinity.** Nothing here is a K_d or a binding free energy. Over a benchmark of
  200 protein–protein complexes with measured affinities, the best structural descriptor
  computed here (atom contacts) explains only a small part of the variance (cross-validated
  r = 0.25 overall, 0.55 for complexes that do not change shape on binding).
- **Whether an assembly is biological.** Area, *S*c, bonds and kept % are evidence. Only
  experiment decides: SEC-MALS, mass photometry, native MS, cross-linking, mutation of the
  hotspots the footprints identify.
- **Dynamics.** A static model cannot say whether an interface slides, opens or exchanges.
  Low *S*c with large area (haemoglobin α1β2) is a hint, not proof; molecular dynamics,
  3D variability analysis of cryo-EM data or hydrogen–deuterium exchange address it.
- **Bonds below the resolution.** At worse than ~3 Å, write "consistent with" for
  individual bonds, and check the map at every residue you discuss.

---

## 16. References

- Eisenberg D, McLachlan AD (1986) Solvation energy in protein folding and binding.
  *Nature* 319:199–203.
- Lawrence MC, Colman PM (1993) Shape complementarity at protein/protein interfaces.
  *J Mol Biol* 234:946–950.
- Krissinel E, Henrick K (2007) Inference of macromolecular assemblies from crystalline
  state. *J Mol Biol* 372:774–797. (PISA; the buried-area convention)
- Marsh JA, Teichmann SA (2011) Relative solvent accessible surface area predicts protein
  conformational changes upon binding. *Structure* 19:859–867. (A_rel)
- Perutz MF (1970) Stereochemistry of cooperative effects in haemoglobin. *Nature*
  228:726–739.
- Shrake A, Rupley JA (1973) Environment and exposure to solvent of protein atoms.
  *J Mol Biol* 79:351–371. (accessible surface)
