"""Calibration figure: the reference benchmarks alone, without any model.

    python tools/make_calibration_figure.py [OUT_PREFIX]      # default fig_calibration

Draws the four reference panels of fig_packing and fig_assembly_context (c and d of each)
from the benchmark tables, with the same colours, zones and class edges as the pipeline:
  a  Sc of crystal interfaces of known biology by kind of complex, and validated lattice
     contacts (benchmarks/sc_calibration/sc_reference.csv)
  b  Sc against buried area per side, size x fit quadrants (same table)
  c  A_rel against the arm index for the 97 reference chains
     (benchmarks/assembly_context/reference_chains.csv)
  d  buried area per contact by kind of complex
     (benchmarks/assembly_context/crystal_contacts.csv)
Writes OUT_PREFIX.png (600 dpi) and OUT_PREFIX.pdf.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
import figstyle as fs

OUT = sys.argv[1] if len(sys.argv) > 1 else 'fig_calibration'
BENCH = os.path.join(ROOT, 'benchmarks')
SC = pd.read_csv(os.path.join(BENCH, 'sc_calibration', 'sc_reference.csv'))
REFC = pd.read_csv(os.path.join(BENCH, 'assembly_context', 'reference_chains.csv'))
XTL = pd.read_csv(os.path.join(BENCH, 'assembly_context', 'crystal_contacts.csv'))
SC['contact_role'] = SC.contact_role.fillna('')

mpl.rcParams.update({'figure.dpi': 200, 'savefig.dpi': 600, 'font.size': 8,
                     'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 6, 'ytick.labelsize': 6,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'sans-serif', 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
REF_MAIN, REF_SEC, LAT = '#8DB3DA', '#E8C04A', '#A8A8A8'   # as in 03_make_figures.py
GREY = '#8A8A8A'
rng = np.random.default_rng(1)

# class edges and zones, identical to 03_make_figures.py
SC_MAX = 0.75
SC_BANDS = [(0.60, 1.00, '#E8F0EA', 'tight'), (0.50, 0.60, '#F2F4EF', 'typical\ncomplex'),
            (0.00, 0.50, '#FAF3EA', 'loose')]
SZ_LO, SZ_HI, SC_CUT = 239.0, 814.0, 0.50
AREL_LO, AREL_HI = 1.20, 1.30
CATS = [('homo-oligomer', 'homo-oligomer'), ('hetero-complex', 'hetero-complex'),
        ('obligate', 'obligate oligomer'), ('enzyme-inhibitor', 'enzyme–inhibitor'),
        ('antibody-antigen', 'antibody–antigen'), ('weak/transient', 'weak / transient')]


def tidy(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#AAAAAA')
    ax.tick_params(colors='#666666')


def panel(ax, letter, title):
    ax.set_title(title, fontsize=8, loc='left', pad=4, color=fs.INK)
    ax.text(-0.13, 1.035, letter, transform=ax.transAxes, fontsize=9.5, fontweight='bold',
            ha='left', va='bottom', color=fs.INK)


def bio_colours(roles):
    return [REF_SEC if r == 'secondary' else REF_MAIN for r in roles]


FH = 7.4
fig = plt.figure(figsize=(7.2, FH))
gs = fig.add_gridspec(2, 2, wspace=0.30, hspace=0.62, left=0.095, right=0.975,
                      top=1 - 1.30 / FH, bottom=1.62 / FH)

# ---- a: Sc by kind of complex -----------------------------------------------------------
ax = fig.add_subplot(gs[0, 0])
_xr = len(CATS) + 1 - 0.4 + 0.9
for lo, hi, col, lab in SC_BANDS:
    ax.axhspan(lo, min(hi, SC_MAX), facecolor=col, edgecolor='none', zorder=0)
    if 0 < lo < SC_MAX:
        ax.axhline(lo, color='white', lw=1.1, zorder=1)
    ax.text(_xr - 0.08, min(hi, SC_MAX) - 0.012, lab, fontsize=5.4, color=GREY, ha='right',
            va='top', linespacing=1.25, multialignment='right', zorder=2)
groups = CATS + [('crystal contact', 'crystal lattice')]
for i, (k, _lab) in enumerate(groups):
    # lattice contacts > 670 A^2 were all measured, not sampled: keep the strip random
    vv = SC[(SC.category == k) & (SC.sampling != 'all large lattice')]
    v = vv.sc.values
    if not len(v):
        continue
    jit = np.linspace(-0.19, 0.19, len(v)) if len(v) > 1 else np.array([0.0])
    if k == 'crystal contact':
        ax.scatter(i + jit, v, s=11, facecolor='white', edgecolor=LAT, linewidth=0.8, zorder=4)
    else:
        ax.scatter(i + jit, v, s=11, color=bio_colours(vv.contact_role), edgecolor='white',
                   linewidth=0.35, zorder=4)
    ax.plot([i - 0.30, i + 0.30], [np.median(v)] * 2, color=fs.INK, lw=1.3, zorder=5)
    ax.text(i, 0.015, f'{len(v)}', ha='center', va='bottom', fontsize=5.2, color=GREY)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels([l for _k, l in groups], rotation=45, ha='right', fontsize=5.9,
                   rotation_mode='anchor')
ax.set_xlim(-0.62, _xr)
ax.set_ylim(0, SC_MAX); ax.set_yticks(np.arange(0, SC_MAX + 0.01, 0.15))
ax.set_ylabel('shape complementarity  $S_\\mathrm{c}$')
panel(ax, 'a', 'Surface fit by kind of complex')
tidy(ax)

# ---- b: Sc against interface size -----------------------------------------------------
ax2 = fig.add_subplot(gs[0, 1], sharey=ax)
xmin, xmax = 0.75 * float(SC.area.min()), 1.3 * float(SC.area.max())
ax2.set_xscale('log'); ax2.set_xlim(xmin, xmax)
_t = [t for t in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if xmin <= t <= xmax]
ax2.set_xticks(_t); ax2.set_xticklabels([f'{t:,}' for t in _t])
ax2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax2.set_xlabel('buried area per side (Å$^2$)')
cells = [(1, SZ_LO, SC_CUT, SC_MAX, '#E4EDF6', 'small, tight'),
         (SZ_LO, SZ_HI, SC_CUT, SC_MAX, '#F1F1EE', 'ambiguous size'),
         (SZ_HI, 1e5, SC_CUT, SC_MAX, '#E1EEE1', 'biological-like'),
         (1, SZ_LO, 0, SC_CUT, '#FAF0CC', 'lattice-like'),
         (SZ_LO, SZ_HI, 0, SC_CUT, '#F1F1EE', ''),
         (SZ_HI, 1e5, 0, SC_CUT, '#F7E5D8', 'large, loose')]
for x0, x1, ya, yb, col, lab in cells:
    ax2.fill_between([x0, x1], ya, yb, color=col, lw=0, zorder=0)
    if lab:
        xa, xb = max(x0, xmin), min(x1, xmax)
        top_ = yb > SC_CUT
        ax2.text(np.sqrt(xa * xb), (yb - 0.012) if top_ else (ya + 0.012), lab, ha='center',
                 va='top' if top_ else 'bottom', fontsize=5.0, color='#7A7A7A', zorder=2)
for x_ in (SZ_LO, SZ_HI):
    ax2.axvline(x_, color='white', lw=1.1, zorder=1)
ax2.axhline(SC_CUT, color='white', lw=1.1, zorder=1)
ax2.axhline(0.60, color='white', lw=0.6, ls=(0, (2, 2)), zorder=1)
lat = SC.category == 'crystal contact'
ax2.scatter(SC.area[lat], SC.sc[lat], s=12, facecolor='white', edgecolor=LAT, linewidth=0.7,
            zorder=2)
for role, col in (('main', REF_MAIN), ('secondary', REF_SEC)):
    m = ~lat & (SC.contact_role == role)
    ax2.scatter(SC.area[m], SC.sc[m], s=12, color=col, edgecolor='white', linewidth=0.3, zorder=3)
rho, _p = spearmanr(np.log(SC.area), SC.sc)
ax2.text(0.985, 0.115, f'Spearman ρ = {rho:.2f} (n = {len(SC)})', transform=ax2.transAxes,
         fontsize=5.4, color='#666666', ha='right', va='bottom', zorder=6)
plt.setp(ax2.get_yticklabels(), visible=False)
panel(ax2, 'b', 'Fit vs interface size')
tidy(ax2)

# ---- c: A_rel against arm index for the reference chains -------------------------------
ax3 = fig.add_subplot(gs[1, 0])
_xr3 = [0.85, max(1.75, float(REFC.a_rel.max()) + 0.08)]
_yr3 = [-0.10, max(0.70, float(REFC.arm_index.max()) + 0.08)]
_tr = mpl.transforms.blended_transform_factory(ax3.transData, ax3.transAxes)
for lo, hi, col, lab in [(_xr3[0] - 1, AREL_LO, '#E8F0EA', 'folds\nalone'),
                         (AREL_LO, AREL_HI, '#F2F4EF', ''),
                         (AREL_HI, _xr3[1] + 1, '#FAF3EA', 'needs\npartners')]:
    ax3.axvspan(lo, hi, color=col, lw=0, zorder=0)
    if lab:
        ax3.text(max(lo, _xr3[0]) + 0.015, 0.97, lab, transform=_tr, ha='left', va='top',
                 fontsize=5.2, color=GREY, linespacing=1.2)
for x_ in (AREL_LO, AREL_HI):
    ax3.axvline(x_, color='white', lw=1.1, zorder=1)
ax3.axhline(0.25, color='#9A9A9A', lw=0.6, ls=(0, (3, 2)), zorder=1)
STY = {'oligomer, subunit folded alone': dict(marker='o', mfc='#8F8F8F', mec='#8F8F8F'),
       'folded partner': dict(marker='o', mfc='#C8C8C8', mec='#C8C8C8'),
       'tail-tube protein, monomeric alone': dict(marker='^', mfc='white', mec='#6F6F6F'),
       'histone fold, unfolded alone': dict(marker='D', mfc='white', mec='#6F6F6F'),
       'folds on binding': dict(marker='s', mfc='white', mec='#6F6F6F'),
       'partly helical alone': dict(marker='v', mfc='white', mec='#6F6F6F')}
NOLABEL = {'folds on binding', 'folded partner'}
OFF = {'Hb': (-0.014, 0.016, 'right'), '20S β': (-0.014, -0.018, 'right'),
       'Hcp1': (0.014, -0.012, 'left'), 'ferritin': (-0.014, 0.0, 'right'),
       '20S α': (0.014, 0.012, 'left'), 'GroEL': (0.014, 0.0, 'left'),
       'P74-26 TTP': (-0.014, 0.0, 'right'), 'λ gpV (7T2E)': (-0.014, 0.0, 'right'),
       'λ gpV (7T4F)': (0.014, 0.012, 'left'), 'SPP1 TTP': (0.014, -0.012, 'left'),
       'YSD1 TTP': (0.0, -0.034, 'center'), 'H3': (0.014, 0.0, 'left'),
       'H4': (0.0, -0.034, 'center'), 'H2A': (0.0, -0.034, 'center'),
       'H2B': (0.014, 0.0, 'left')}
href = []
mono = REFC[REFC.group == 'folded monomer']
if len(mono):                       # no partner, so no arm index: a rug along the bottom
    ax3.plot(mono.a_rel, np.full(len(mono), -0.065), ls='', marker='|', ms=6, mew=0.8,
             color='#7A7A7A', zorder=3)
    href.append(mpl.lines.Line2D([], [], ls='', marker='|', ms=6, mew=0.8, color='#7A7A7A',
                                 label=f'folded monomer, no partner ({len(mono)})'))
for grp, sty in STY.items():
    g = REFC[REFC.group == grp]
    for r in g.itertuples():
        ax3.plot(r.a_rel, r.arm_index, ls='', ms=4.2, mew=0.8, zorder=3, **sty)
        if grp not in NOLABEL and r.name in OFF:
            dx, dy, ha = OFF[r.name]
            ax3.text(r.a_rel + dx, r.arm_index + dy, r.name, fontsize=4.8, color='#7A7A7A',
                     va='center', ha=ha, zorder=6)
    if len(g):
        href.append(mpl.lines.Line2D([], [], ls='', ms=4.2, mew=0.8, label=f'{grp} ({len(g)})',
                                     **sty))
ax3.set_xlim(*_xr3); ax3.set_ylim(*_yr3)
ax3.set_xlabel('relative surface of the subunit alone, A$_{rel}$')
ax3.set_ylabel('arm index')
panel(ax3, 'c', 'Subunits of known solution state')
tidy(ax3)

# ---- d: buried area per contact by kind of complex -------------------------------------
ax4 = fig.add_subplot(gs[1, 1])
ytop = 1.30 * max(800.0, float(XTL.area.quantile(0.98)))
XC = [(k, l, 'biological') for k, l in CATS] + [(None, 'crystal lattice', 'lattice')]
_xd = len(XC) - 0.4 + 1.25
for lo, hi, col, lab in [(0.0, SZ_LO, '#FAF0CC', 'lattice-like'),
                         (SZ_LO, SZ_HI, '#F1F1EE', 'ambiguous'),
                         (SZ_HI, np.inf, '#E1EEE1', 'biological-like')]:
    ax4.axhspan(lo, min(hi, ytop), facecolor=col, edgecolor='none', zorder=0)
    if lo > 0:
        ax4.axhline(lo, color='white', lw=1.1, zorder=1)
    if lo == 0:
        y_, va_ = ytop * 0.015, 'bottom'
    elif min(hi, ytop) - lo < ytop * 0.08:
        y_, va_ = (lo + min(hi, ytop)) / 2, 'center'
    else:
        y_, va_ = min(hi, ytop * 0.90) - ytop * 0.012, 'top'
    ax4.text(_xd - 0.08, y_, lab, fontsize=5.4, color=GREY, ha='right', va=va_, zorder=2)
labs = []
for i, (k, lab, tr) in enumerate(XC):
    v = XTL[(XTL.truth == tr) & ((XTL['class'] == k) if k else True)]
    n_all = len(v)
    over = int((v.area > ytop * 0.86).sum())
    v = v[v.area <= ytop * 0.86]
    jit = rng.uniform(-0.22, 0.22, len(v))
    if over:
        ax4.text(i, ytop * 0.905, f'+{over}', ha='center', va='center', fontsize=5.0,
                 color=GREY, zorder=3)
    if tr == 'lattice':
        ax4.scatter(i + jit, v.area, s=9, facecolor='white', edgecolor=LAT, linewidth=0.7,
                    zorder=3)
    else:
        ax4.scatter(i + jit, v.area, s=10, edgecolor='white', linewidth=0.3, zorder=3,
                    color=bio_colours(v.contact_role.fillna('main')))
    vv = XTL[(XTL.truth == tr) & ((XTL['class'] == k) if k else True)]
    ax4.plot([i - 0.28, i + 0.28], [vv.area.median()] * 2, color=fs.INK, lw=1.1, zorder=4)
    bd = 1000 * float((vv.n_hbond + vv.n_salt).sum()) / max(float(vv.area.sum()), 1e-9)
    ax4.text(i, ytop * 0.985, f'{bd:.0f}', ha='center', va='top', fontsize=5.6, color='#555555',
             zorder=3)
    labs.append(f'{lab} ({n_all})')
ax4.set_ylim(0, ytop)
ax4.set_yticks([t for t in mpl.ticker.MaxNLocator(5).tick_values(0, ytop) if t <= ytop * 0.86])
ax4.set_ylabel('buried area per contact\n(Å$^2$ per side; top row: bonds per 1000 Å$^2$)',
               fontsize=6.6, linespacing=1.3)
ax4.set_xticks(range(len(XC)))
ax4.set_xticklabels(labs, rotation=36, ha='right', fontsize=5.9, rotation_mode='anchor')
ax4.set_xlim(-0.8, _xd)
panel(ax4, 'd', 'Buried area by kind of complex')
tidy(ax4)

# ---- header legend and footnote ---------------------------------------------------------
fig.text(0.095, 1 - 0.08 / FH, 'Calibration: crystal structures and subunits of known biology',
         fontsize=8.5, ha='left', va='top', color=fs.INK)
hc = [mpl.lines.Line2D([], [], marker='o', ls='', ms=4.2, mfc=REF_MAIN, mec='white',
                       label='biological, main'),
      mpl.lines.Line2D([], [], marker='o', ls='', ms=4.2, mfc=REF_SEC, mec='white',
                       label='biological, secondary (< ½ of the largest)'),
      mpl.lines.Line2D([], [], marker='o', ls='', ms=4.2, mfc='white', mec=LAT, mew=0.8,
                       label='crystal lattice (validated)')]
lg = fig.legend(handles=hc, title='contacts (a, b, d)', title_fontsize=6.6, frameon=False,
                fontsize=6.0, loc='upper left', bbox_to_anchor=(0.085, 1 - 0.30 / FH), labelspacing=0.35,
                handletextpad=0.4)
lg._legend_box.align = 'left'
lg2 = fig.legend(handles=href, title='subunits (c)', title_fontsize=6.6, frameon=False,
                 fontsize=6.0, loc='upper left', bbox_to_anchor=(0.43, 1 - 0.30 / FH), ncol=2,
                 labelspacing=0.35, handletextpad=0.4, columnspacing=1.2)
lg2._legend_box.align = 'left'
nb = int((XTL.truth == 'biological').sum()); nl = int((XTL.truth == 'lattice').sum())
nused = int((REFC.group != 'partly helical alone').sum())
fig.text(0.095, 0.012,
         f'a, b: {len(SC)} crystal interfaces with Sc computed by this code (51 curated, the rest from 159 '
         f'crystals); lattice contacts validated (open screw or translation, or\nincluded in neither the '
         f'author nor the PISA assembly). Classes: tight ≥ 0.60, typical complex 0.50–0.60, loose < 0.50; '
         f'values read ~0.10 below the original sc\nprogram. Numbers at the foot of a = interfaces per '
         f'group. b: size × fit quadrants, size edges 239 / 814 Å$^2$ per side (20 % / 80 % likely '
         f'biological).\nc: {nused} chains of known solution behaviour set the A$_{{rel}}$ bands (< 1.20 '
         f'folds alone, ≥ 1.30 needs partners); syntaxin 1A (partly helical alone) is shown but not used. '
         f'A$_{{rel}}$ =\nsurface of the chain alone / 4.44·M$^{{0.77}}$ (Marsh & Teichmann 2011); dashed '
         f'line: arm index 0.25. d: {len(XTL):,} interface types from 174 crystals ({nb} biological,\n'
         f'{nl} validated lattice); main = at least half the largest contact of either chain; lines = '
         f'medians; +n = contacts above the axis; top row = bonds per 1000 Å$^2$.',
         fontsize=5.2, color=GREY, ha='left', va='bottom', linespacing=1.45)

fig.savefig(OUT + '.png', dpi=600); fig.savefig(OUT + '.pdf'); plt.close(fig)
print('wrote', OUT + '.png', OUT + '.pdf')
