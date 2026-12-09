# Reference chains for fig_assembly_context

`reference_chains.csv` places subunits of known solution behaviour on the two
folding-on-assembly axes that step 02 writes to `chain_folding.csv`.
Step 03 draws them as the grey reference cloud.

| column | meaning |
|---|---|
| a_rel | relative solvent-accessible surface of the chain taken out of the complex: SASA / (4.44 * M^0.77) (Marsh & Teichmann 2011, *Structure* 19:859) |
| arm_index | share of the chain's inter-chain heavy-atom contacts (<= 4 A) made by residues with fewer than 5 own-chain CA neighbours within 10 A (abs(i - j) >= 3) |

Groups:

- **folded monomer:** 193L, 1UBQ, 4PTI, 7RSA, 1HRC, 2CI2, 1CRN, plus 60 monomers of the v2 crystal set. These have A_rel only (no partners) and calibrate the expected-surface formula for this code: 0.88-1.21 (median 1.03).
- **folds on binding** (v2): chains shown to be unstructured or unfolded alone and folded in the complex: SNAP-25 and synaptobrevin (1SFC), ACTR and CBP NCBD (1KBH), p27 KID (1JSU), CREB pKID (1KDX), p53 tetramerisation domain (1C26), GCN4 leucine zipper (2ZTA), Arc repressor (1ARR), E-cadherin cytoplasmic domain (1I7X); the paper behind each is in the `evidence` column.
- **folded partner** (v2): the folded partners in those complexes (Cdk2, cyclin A, CBP KIX, β-catenin), as controls.
- **oligomer, subunit folded alone:**
  - GroEL 1KP8, haemoglobin 4HHB, Hcp1 1Y12 (hexamer in solution), ferritin 2FHA.
  - Archaeal 20S proteasome α and β (1PMA). The α7 ring self-assembles, while the β subunit is monomeric alone but folded.
- **tail-tube protein, monomeric alone:**
  - phage λ gpV (7T2E, 7T4F), SPP1 gp17.1 (6YEG), YSD1 (6XGR) and P74-26 (8ED0).
  - Rings were rebuilt from the deposited chains by their helical operators. The arm index is for a chain of the middle ring.
- **histone fold, unfolded alone:** H3, H4, H2A and H2B from the nucleosome 1KX5. The arm index counts protein-protein contacts only.

All values were computed with InterACCT's Shrake-Rupley settings (probe 1.40 A, 100 points, heavy atoms, ligands and waters removed).

## crystal_contacts.csv (panel d of fig_assembly_context)

Version 3 (December 2026): 1,189 interface types from 174 crystal structures, the 19 of the avidity
crystal benchmark (`source` = v1) plus non-redundant X-ray structures (`source` = v2; how they were
chosen and measured: `../reference_v2/README.md`). Every chain pair in a cluster built from the
asymmetric unit plus its symmetry images is labelled **biological** (243) when it reproduces a chain
pair of the author-defined PDB assembly, otherwise **lattice**. Only validated lattice contacts are
kept (946; column `lattice_status`): open screw/translation geometry, or authors and PISA agree, or
the hand-picked v1 set. Biological interfaces carry `contact_role` (main = at least half the
largest biological interface of its crystal, `rel_to_largest`).

Columns: `pdb`, `source`, `class` (homo-oligomer, hetero-complex, obligate, enzyme-inhibitor,
antibody-antigen, weak/transient, monomer (lattice only)), `truth` (biological / lattice), `copies`, `area` (Å² per side), `n_hbond`,
`n_salt`, `bonds` (H-bonds + salt bridges + disulfides), `bond_density`, `gain` (−ΔG_solv; v2 only).

The two zone edges in panels b and d come from this table: a contact of 239 Å² per side is 20 % and
one of 814 Å² 80 % likely to be biological (class-balanced logistic fit; CIs 200–300 and 733–900).
Earlier edges were 440 / 655 (v1, 19 crystals) and 566 / 670 (v2, before lattice validation). Bond densities in the
top row of panel d use H-bonds + salt bridges only, the same definition as for the model in panel b.
