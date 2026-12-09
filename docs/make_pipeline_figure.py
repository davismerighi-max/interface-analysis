"""Draw the pipeline as a flow diagram (docs/pipeline_flow.png, the README figure).

    cd docs && python make_pipeline_figure.py

Laid out in INCH coordinates (ax limits = figure size) so rounded corners stay round.
Text is wrapped against measured glyph widths and every box is sized to its content.
"""
import sys, os
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import figstyle as fs

FW = 7.2
INK, MUT, FILE = fs.INK, '#6E6E6E', '#B07A3A'
GROUP = {'01': dict(chip='#EDF3FA', edge='#B4CCE3', dark='#2C6FAD'),
         '02': dict(chip='#EDF5F1', edge='#B2D5C4', dark='#2E7D5B'),
         '03': dict(chip='#F3F0F8', edge='#C8BCDD', dark='#6B4E9E'),
         '05': dict(chip='#FBF2EA', edge='#E5C4A6', dark='#B0652A'),
         '06': dict(chip='#F1F3F4', edge='#C5CDD2', dark='#4F5F6A'),
         '04': dict(chip='#FAFAF8', edge='#C9C9C5', dark='#8A8A8A')}
MARG, GAPC = 0.10, 0.30
CW = (FW - 2 * MARG - 2 * GAPC) / 3.0
TXTW = CW - 0.20
_FP = {'sans': FontProperties(family='DejaVu Sans'),
       'sansb': FontProperties(family='DejaVu Sans', weight='bold'),
       'mono': FontProperties(family='DejaVu Sans Mono')}


def tw(s, size, face='sans'):
    return TextPath((0, 0), s, size=size, prop=_FP[face]).get_extents().width / 72.0 if s else 0.0


def lh(size):
    return 1.40 * size / 72.0


def split(text, width, size, face='sans'):
    lines, cur = [], ''
    for word in text.split(' '):
        trial = (cur + ' ' + word).strip()
        if tw(trial, size, face) <= width or not cur:
            cur = trial
        else:
            lines.append(cur); cur = word
    return lines + ([cur] if cur else [])


def box(ax, x, y, w, h, fc, ec, lw=0.8, r=0.05, z=2, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
                                zorder=z))


def arrow(ax, p0, p1, color, lw=1.6, ms=10):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=ms, color=color,
                                 linewidth=lw, shrinkA=0, shrinkB=0, zorder=4))


def text_block(ax, x, y, text, width, size, color=INK, weight='normal'):
    for ln in split(text, width, size, 'sansb' if weight == 'bold' else 'sans'):
        ax.text(x, y, ln, fontsize=size, color=color, va='top', fontweight=weight, zorder=5)
        y -= lh(size)
    return y


# ---------------------------------------------------------------- content
# one chip per stage: what it does, the library that does it, the main files it writes
STEPS = {
    '01': dict(cmd='01_interface_analysis.py', what='measure', chips=[
        ('read the model; keep ligands, ions and modified residues', 'Biopython',
         ['ligands.csv']),
        ('group chains into entities; find the point group and symmetry environments',
         'symmetry.py (Kabsch)', ['run_config.json', 'chain_environments.csv']),
        ('contacting chain pairs, sorted into symmetry orbits', 'SciPy cKDTree',
         ['orbits.csv']),
        ('buried surface per atom, residue and interface', 'Biopython Shrake-Rupley',
         ['interfaces_summary.csv']),
        ('H-bonds, salt bridges, hydrophobic contacts, disulfides, isopeptides, metal '
         'bridges; ligand contacts', 'geometry', ['interface_bonds.csv',
                                                  'interface_links.csv',
                                                  'ligand_contacts.csv']),
        ('shape complementarity Sc', 'interface_shape.py (scikit-image)',
         ['interface_shape.csv'])]),
    '02': dict(cmd='02_derive_tables.py', what='derive', chips=[
        ('burial inside the whole assembly; secondary structure',
         'Biopython, pydssp', ['residue_burial_assembly.csv']),
        ('footprints per symmetry environment; interface budgets',
         'pandas', ['footprints_by_environment.csv', 'subunit_budget.csv']),
        ('chemistry, ΔG_solv, stacking and cation–π per interface category', 'pandas',
         ['interface_energetics.csv', 'interaction_density_by_category.csv']),
        ('folding on assembly: A_rel and arm index per chain', 'Biopython',
         ['chain_folding.csv']),
        ('statistics with symmetry copies as replicates', 'SciPy stats',
         ['stats_summary.txt'])]),
    '03': dict(cmd='03_make_figures.py', what='draw', chips=[
        ('footprints per protein: burial, contacts, ΔG, conservation', 'matplotlib',
         ['figN_<protein>_footprints']),
        ('inventory, area partition, architecture, chemistry, contact maps, networks',
         'matplotlib', ['fig_inventory', 'fig_architecture', 'fig_interaction_networks']),
        ('packing and assembly context against the crystal benchmark; avidity',
         'matplotlib', ['fig_packing', 'fig_assembly_context', 'fig_avidity']),
        ('ligand pockets', 'matplotlib', ['fig_ligands']),
        ('3D renders and ChimeraX scripts', 'render_assembly.py',
         ['fig_render_*', 'model_interfaces.pdb', 'chimerax_*.cxc'])]),
    '05': dict(cmd='05_assemblies.py', what='assemblies', chips=[
        ('take the model apart weakest interface first; classify every piece; '
         'disulfides tracked separately', 'NumPy + pandas',
         ['assembly_candidates.csv', 'assemblies_summary.txt', 'assembly_NN_*.pdb', 'fig_assemblies'])]),
    '06': dict(cmd='06_organise_results.py', what='organise', chips=[
        ('one folder per figure, with its tables, the reading guide and the run report',
         'plain files', ['MODEL_results/', 'HOW_TO_READ_THE_RESULTS'])]),
    '04': dict(cmd='04_pisa_concordance.py', what='optional', chips=[
        ('cross-check buried areas against PISA; the only step that uses the network',
         'PDBe PISA', ['pisa_concordance.csv'])]),
}

SA, ST, SO = 5.0, 4.5, 4.4


def chip_h(chip):
    act, tool, outs = chip
    return (0.06 + len(split(act, TXTW, SA)) * lh(SA) + 0.01 + lh(ST)
            + (0.03 + len(outs) * lh(SO) * 1.1 if outs else 0) + 0.03)


def column_h(st):
    return 0.22 + 0.07 + sum(chip_h(c) for c in st['chips']) + 0.05 * (len(st['chips']) - 1)


def draw_column(ax, x0, ytop, tag, dashed=False):
    st, g = STEPS[tag], GROUP[tag]
    hh = 0.22
    box(ax, x0, ytop - hh, CW, hh, g['dark'], g['dark'], lw=0, r=0.045, z=3)
    ax.text(x0 + 0.09, ytop - hh / 2, tag, fontsize=6.2, color='white', va='center',
            fontweight='bold', zorder=5)
    ax.text(x0 + 0.29, ytop - hh / 2, st['cmd'], fontsize=5.5, color='white', va='center',
            family='DejaVu Sans Mono', zorder=5)
    ax.text(x0 + CW - 0.08, ytop - hh / 2, st['what'], fontsize=5.0, color='white',
            va='center', ha='right', style='italic', zorder=5)
    y = ytop - hh - 0.07
    for i, chip in enumerate(st['chips']):
        act, tool, outs = chip
        h = chip_h(chip)
        box(ax, x0, y - h, CW, h, g['chip'], g['edge'], lw=0.7, r=0.04, z=3,
            ls='--' if dashed else '-')
        yt = text_block(ax, x0 + 0.09, y - 0.045, act, TXTW, SA, '#2F2F2F')
        ax.text(x0 + 0.09, yt - 0.01, tool, fontsize=ST, color=g['dark'],
                fontweight='bold', va='top', zorder=5)
        yt -= 0.01 + lh(ST)
        if outs:
            yt -= 0.018
            ax.plot([x0 + 0.09, x0 + CW - 0.09], [yt + 0.008] * 2, lw=0.5,
                    color='#E4D3BE', zorder=4)
            yt -= 0.008
            for nm in outs:
                ax.text(x0 + 0.10, yt, nm, fontsize=SO, color=FILE, va='top',
                        family='DejaVu Sans Mono', zorder=5)
                yt -= lh(SO) * 1.1
        if i < len(st['chips']) - 1:
            arrow(ax, (x0 + CW / 2, y - h - 0.005), (x0 + CW / 2, y - h - 0.045),
                  g['edge'], lw=1.0, ms=6)
        y -= h + 0.05
    return y + 0.05


# ---------------------------------------------------------------- layout
TITLE, INROW = 0.62, 0.60
ROW1 = max(column_h(STEPS[t]) for t in ('01', '02', '03'))
ROW2 = max(column_h(STEPS[t]) for t in ('05', '06', '04'))
GAPR, FOOT = 0.36, 0.30
FH = TITLE + INROW + ROW1 + GAPR + ROW2 + FOOT

fig = plt.figure(figsize=(FW, FH))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis('off')
X = [MARG + k * (CW + GAPC) for k in range(3)]

ax.text(MARG, FH - 0.16, 'InterACCT pipeline', fontsize=9.5, color=INK, va='top',
        fontweight='bold')
text_block(ax, MARG, FH - 0.38, 'One model in, every interface measured, compared with '
           'crystal structures of known biology, and drawn. The steps run in order in one '
           'working folder; each reads what the previous one wrote.', FW - 2 * MARG, 5.6, MUT)

# inputs and references
yin = FH - TITLE
hin = INROW - 0.20
box(ax, X[0], yin - hin, CW * 2 + GAPC, hin, '#EAF0F7', '#9DB9D6')
ax.text(X[0] + 0.09, yin - 0.06, 'MODEL.pdb / MODEL.cif', fontsize=5.6, color=INK,
        va='top', fontweight='bold')
text_block(ax, X[0] + 0.09, yin - 0.18, 'optional: proteins.fasta (names and colours), '
           'ligand names, an alignment or ConSurf grades per protein (conservation), '
           '--resolution', CW * 2 + GAPC - 0.18, 4.8, MUT)
box(ax, X[2], yin - hin, CW, hin, '#FFF8EC', '#E2C48F')
ax.text(X[2] + 0.09, yin - 0.06, 'benchmarks/', fontsize=5.6, color=INK, va='top',
        fontweight='bold', family='DejaVu Sans Mono')
text_block(ax, X[2] + 0.09, yin - 0.18, '174 crystals (1,189 interface types), '
           '429 Sc values, 97 reference chains', CW - 0.18, 4.8, MUT)

y1 = yin - INROW
arrow(ax, (X[0] + CW / 2, yin - hin - 0.01), (X[0] + CW / 2, y1 + 0.01), '#2C6FAD')
arrow(ax, (X[2] + CW / 2, yin - hin - 0.01), (X[2] + CW / 2, y1 + 0.01), '#C9A05A')

bot = [draw_column(ax, X[k], y1, t) for k, t in enumerate(('01', '02', '03'))]
for k, t in enumerate(('02', '03')):
    arrow(ax, (X[k] + CW + 0.02, y1 - 0.11), (X[k + 1] - 0.02, y1 - 0.11),
          GROUP[t]['dark'], lw=1.6, ms=9)

y2 = y1 - ROW1 - GAPR
# 03 -> 05: down from step 03, along the gap, into step 05
yr = y2 + GAPR * 0.5
c = GROUP['05']['dark']
ax.plot([X[2] + CW / 2] * 2, [bot[2] - 0.02, yr], lw=1.6, color=c, zorder=3)
ax.plot([X[2] + CW / 2, X[0] + CW / 2], [yr, yr], lw=1.6, color=c, zorder=3)
arrow(ax, (X[0] + CW / 2, yr), (X[0] + CW / 2, y2 + 0.01), c)
draw_column(ax, X[0], y2, '05')
draw_column(ax, X[1], y2, '06')
arrow(ax, (X[0] + CW + 0.02, y2 - 0.11), (X[1] - 0.02, y2 - 0.11), GROUP['06']['dark'],
      lw=1.6, ms=9)
draw_column(ax, X[2], y2, '04', dashed=True)

text_block(ax, MARG, FOOT - 0.06, 'Every step writes run_report.txt (ok / DEFAULT / '
           'WARNING / SKIPPED / FAILED) and needs no network, except the optional step 04. '
           'Every figure is saved as PNG (600 dpi) and PDF.', FW - 2 * MARG, 5.0, MUT)

fig.savefig('pipeline_flow.png', dpi=300, facecolor='white')
print(f'wrote pipeline_flow.png ({FW} x {FH:.2f} in)')
