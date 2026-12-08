# Reference chains for fig_assembly_context

`reference_chains.csv` places subunits of known solution behaviour on the two
folding-on-assembly axes that step 02 writes to `chain_folding.csv`.
Step 03 draws them as the grey reference cloud.

| column | meaning |
|---|---|
| a_rel | relative solvent-accessible surface of the chain taken out of the complex: SASA / (4.44 * M^0.77) (Marsh & Teichmann 2011, *Structure* 19:859) |
| arm_index | share of the chain's inter-chain heavy-atom contacts (<= 4 A) made by residues with fewer than 5 own-chain CA neighbours within 10 A (abs(i - j) >= 3) |

Groups:

- **folded monomer:** 193L, 1UBQ, 4PTI, 7RSA, 1HRC, 2CI2, 1CRN. These have A_rel only (no partners) and calibrate the expected-surface formula for this code: 0.93-1.07.
- **oligomer, subunit folded alone:**
  - GroEL 1KP8, haemoglobin 4HHB, Hcp1 1Y12 (hexamer in solution), ferritin 2FHA.
  - Archaeal 20S proteasome α and β (1PMA). The α7 ring self-assembles, while the β subunit is monomeric alone but folded.
- **tail-tube protein, monomeric alone:**
  - phage λ gpV (7T2E, 7T4F), SPP1 gp17.1 (6YEG), YSD1 (6XGR) and P74-26 (8ED0).
  - Rings were rebuilt from the deposited chains by their helical operators. The arm index is for a chain of the middle ring.
- **histone fold, unfolded alone:** H3, H4, H2A and H2B from the nucleosome 1KX5. The arm index counts protein-protein contacts only.

All values were computed with InterACCT's Shrake-Rupley settings (probe 1.40 A, 100 points, heavy atoms, ligands and waters removed).

## crystal_contacts.csv (panel d of fig_assembly_context)

157 interface types from 19 crystal structures (the avidity crystal benchmark): every chain pair in a
cluster built from the asymmetric unit plus its symmetry images, labelled **biological** (27) when it
reproduces a chain pair of the author-defined PDB assembly, otherwise **lattice** (130).

Columns: `pdb`, `asu1`, `asu2`, `class` (obligate, enzyme-inhibitor, antibody-antigen, weak/transient,
monomer (lattice only)), `truth` (biological / lattice), `copies`, `area` (Å² per side), `n_hbond`,
`n_salt`, `bonds` (H-bonds + salt bridges + disulfides).

The two zone edges in panels b and d come from this table: 440 Å² per side best separates biological
from lattice contacts (area AUC 0.93), and 655 Å² is the largest lattice contact. Bond densities in the
top row of panel d use H-bonds + salt bridges only, the same definition as for the model in panel b.
