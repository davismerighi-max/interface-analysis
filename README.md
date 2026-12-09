# InterACCT

**INTERface Analysis for Cryo-EM and Crystallography Targets.** One refined model (`.pdb` or `.cif`) in; every interface measured, compared with crystal structures of known biology, and drawn as publication-ready figures.

Symmetry, chains and proteins are measured from the model, never declared, so a C1 dimer, a D18 ring, a capsid, a protein–DNA complex or a ribosome all take the same path.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/davismerighi-max/interface-analysis/blob/main/notebooks/interface_analysis_colab.ipynb)

No installation: open the notebook, fill in the form in box ①, press ▶ on box ②.

<p align="center"><img src="docs/pipeline_flow.png" width="760"></p>

## Quick start

```bash
git clone https://github.com/davismerighi-max/interface-analysis.git
pip install -r interface-analysis/requirements.txt

mkdir MODEL && cp MODEL.pdb MODEL/ && cd MODEL      # one folder per model
CODE=../interface-analysis
python $CODE/01_interface_analysis.py MODEL.pdb --resolution 3.2 --proteins proteins.fasta
python $CODE/02_derive_tables.py      MODEL.pdb
python $CODE/03_make_figures.py       MODEL.pdb
python $CODE/05_assemblies.py         MODEL.pdb --render
python $CODE/06_organise_results.py   MODEL.pdb       # -> MODEL_results/
```

- **Results** are in `MODEL_results/`, one folder per figure with its tables. Every results folder starts with **`HOW_TO_READ_THE_RESULTS`**, which explains each figure and table with worked examples ([read it here](docs/HOW_TO_READ_THE_RESULTS.md)).
- **`run_report.txt`** says what ran, what used defaults and what failed.
- **Options:** every script lists its own with `--help`.
- **Shape complementarity** is the slow part: about a minute for a dimer, ten minutes or more for 30+ chains. `--no-shape` gives a quick first look without it.
- **Network:** steps 01–03, 05 and 06 work offline. Only the optional `04_pisa_concordance.py` contacts a server.

## Inputs (all optional except the model)

| file | option | gives |
|---|---|---|
| `proteins.fasta`, headers `>name_#RRGGBB` | `--proteins` (step 01) | names and colours, matched to chains by sequence; DNA/RNA records name both strands |
| `CODE  name  #RRGGBB` per line | `--ligand-names` (step 01) | names and colours of bound ligands |
| alignment (FASTA, A3M, Clustal, Stockholm) or ConSurf `.grades` | `--msa` / `--conservation` (step 03) | conservation track on the footprints |

## Read the numbers with care

- **Buried area** is per side: half the total, pairwise, as in PISA.
- **ΔG_solv** is an atomic solvation term (Eisenberg & McLachlan). It is not a binding free energy.
- **Sc** classes were calibrated with this code and read about 0.10 below the original *sc* program. Sc measures fit, not affinity.
- **Contact-size zones** (239 / 814 Å²) and the Sc reference come from 174 crystals with validated lattice contacts (`benchmarks/`). A small *secondary* contact inside an assembly with larger *main* contacts is not evidence against that assembly.
- **Candidate-assembly cut-offs** (kept ≥ 0.67 / 0.50) are a stated heuristic. PISA ranks assemblies by ΔG_diss.
- **Bonds** from maps worse than about 3 Å are tentative.

## With an AI assistant

[`CLAUDE.md`](CLAUDE.md) tells a coding assistant (Claude Code, Claude Science or similar) how to run the pipeline and how to explain each output with its caveats.

## Requirements and licence

Python ≥ 3.9 with Biopython, NumPy, pandas, SciPy, matplotlib, pydssp and scikit-image (`requirements.txt`). There are no compiled extensions and no external programs.

MIT licence ([LICENSE](LICENSE)). If InterACCT helps your work, please cite it (reference to follow).
