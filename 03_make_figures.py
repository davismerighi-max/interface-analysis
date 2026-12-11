"""Step 03 — figures, for any assembly and any point group.

    python 03_make_figures.py MODEL.{pdb,cif}

Generalised from the tail1-specific original. Entity names, colours, the number of
footprint figures and the number of budget rows all follow the model.

Two adaptations matter scientifically:

* In a HOMO-OLIGOMER every partner is the same protein, so "buried by entity X" says
  nothing. The footprint bars then colour by which distinct INTERFACE the surface
  belongs to instead, which is the informative question for a single-protein shell.
* When the resolution implies low bond confidence, the contact maps still draw the
  geometry but the bond overlays are labelled tentative in the legend, so a reader
  cannot mistake them for assignments.

Figures: fig1..figN footprints (one per entity), fig_architecture, fig_inventory,
fig_chemistry, fig_contact_maps, fig_area_partition, figS1_contact_maps_all.
"""
import sys, os, json, argparse, re, collections
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from Bio.PDB import PDBParser, MMCIFParser, PDBIO, MMCIFIO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs

ap = argparse.ArgumentParser(description='Step 03 — figures and a ChimeraX colouring script.')
ap.add_argument('model', nargs='?', default='model.pdb')
ap.add_argument('--per-line', type=int, default=350, metavar='N',
                help='residues per line in the footprint figures; long chains are wrapped '
                     'onto several rows so the bars stay readable (default 350)')
ap.add_argument('--flip-axis', action='store_true',
                help='show the model upside down: turn the symmetry frame 180 degrees about an '
                     'axis perpendicular to the symmetry axis (a rotation, not a mirror: height '
                     'and angle both change sign). Applies to the contact topology plot and '
                     'the 3D renders.')
ap.add_argument('--colours', default=None, metavar='SPEC',
                help='pin protein colours, e.g. "tube=#8CB4DC,belt=#F79E72,fibre=#95C892". '
                     'Unnamed proteins keep the default palette.')
ap.add_argument('--conservation', default=None, metavar='FILE',
                help='optional per-residue conservation. Accepts a ConSurf .grades file or a '
                     'CSV/TSV with columns resi,score and optionally protein and chain. '
                     'Adds a conservation track under each footprint panel.')
ap.add_argument('--msa', default=None, metavar='SPEC',
                help='compute conservation from an ALIGNED FASTA, e.g. "aln.fasta" or '
                     '"tube=tube.fasta,belt=belt.fasta". The first sequence is taken as the '
                     'reference. This is NOT ConSurf: it is a Henikoff-weighted Shannon '
                     'entropy binned into 9 grades, which needs no network and no external '
                     'program. Prefer --conservation with a real ConSurf .grades file when '
                     'you have one.')
ap.add_argument('--solvation-track', dest='solvation_track', action='store_true',
                default=True,
                help='per-residue Eisenberg solvation ΔG strip under each footprint. On '
                     'by default; use --no-solvation-track to leave it out.')
ap.add_argument('--no-solvation-track', dest='solvation_track', action='store_false',
                help='drop the ΔG strip from the footprint figures.')
ap.add_argument('--dg-colours', default=None, metavar='PAYS,COSTS',
                help='two colours for the burial-ΔG scale of the footprints: the colour for '
                     'burial that pays (favourable) and for burial that costs, as hex codes or '
                     'matplotlib names, e.g. "#2C6FAD,#E08214" (the default) or "teal,crimson"')
ap.add_argument('--cons-colours', default=None, metavar='VARIABLE,CONSERVED',
                help='two colours for the conservation track of the footprints: grade 1 '
                     '(variable) and grade 9 (conserved), with white at grade 5, as hex codes '
                     'or matplotlib names, e.g. "#10C8D1,#A02560" (the default, ConSurf) or '
                     '"grey,darkgreen"')
ap.add_argument('--no-interaction-track', action='store_true',
                help='omit the per-residue interaction-type track from the footprint figures')
ap.add_argument('--network-min', type=int, default=3, metavar='N',
                help='an interface is drawn in the interaction-network figure only if it '
                     'makes at least N specific interactions (default 3). Interfaces '
                     'carrying a covalent link are always drawn, however few.')
ap.add_argument('--phobic-min', type=int, default=3, metavar='N',
                help='draw a hydrophobic edge in the network figure when two residues make '
                     'at least N apolar atom contacts (default 3; our own threshold for residue pairs). This is what holds a '
                     'non-specific interface together; set higher to thin it out.')
ap.add_argument('--ligand-phobic-min', type=int, default=1, metavar='N',
                help='a residue makes a hydrophobic contact with a bound ligand when it has '
                     'at least N carbon/sulfur atom pairs with it within 4.0 A (default 1, '
                     'as in PLIP, LigPlot+ and Arpeggio). Used by the ligand panels of the '
                     'network figure, the 3D renders and the ChimeraX scripts.')
ap.add_argument('--network-per-page', type=int, default=6, metavar='N',
                help='panels per network figure; the rest spill onto further figures')
ap.add_argument('--sc-offset', type=float, default=0.0, metavar='X',
                help='shift the Sc class edges down by X (default 0). The edges are '
                     'calibrated on THIS implementation (0.5 A grid) against 31 interfaces of '
                     'known biology and 20 unique crystal-lattice contacts, so no offset is needed; '
                     'use it only to compare with values from the original sc program, which '
                     'read about 0.10 higher (--sc-offset -0.10).')
ap.add_argument('--partner-colours', default='auto', choices=['auto', 'molecule', 'subunit', 'chain'],
                help='colour the partner segments of the budget and footprint figures by '
                     'partner MOLECULE, or by partner SUBUNIT (symmetry environment) in shades '
                     'of the molecule colour, so e.g. the two strands of a DNA are told apart. '
                     'auto (default): budgets by CHAIN (one row and one shade per chain) when '
                     'the model has at most 8 chains, otherwise by subunit; footprints by '
                     'subunit when the model has at most 6 environments, otherwise by molecule. '
                     'chain: budgets by chain whatever the size.')
ap.add_argument('--bsa-min', type=float, default=10.0, metavar='A2',
                help='minimum buried area for a residue to be coloured in the ChimeraX '
                     'script; everything below stays grey (default 10 A2)')
ap.add_argument('--no-render', dest='render', action='store_false',
                help='skip the two licorice renders of the whole model (coloured by burying '
                     'partner and by interaction type)')
ap.add_argument('--render-view', default='62,20', metavar='ELEV,AZIM',
                help='camera for those renders, in degrees: elevation 0 = side view with the '
                     'symmetry axis up, 90 = looking down the axis (default 62,20, the view '
                     'used by 05_assemblies.py)')
args = ap.parse_args()
MODEL = args.model
if args.dg_colours:
    _dgc = [c_.strip() for c_ in args.dg_colours.split(',') if c_.strip()]
    if len(_dgc) != 2 or not all(mpl.colors.is_color_like(c_) for c_ in _dgc):
        sys.exit(f'--dg-colours needs two colours separated by a comma, got {args.dg_colours!r}')
    fs.SOLV_GOOD, fs.SOLV_BAD = (mpl.colors.to_hex(c_) for c_ in _dgc)
if args.cons_colours:
    _ccc = [c_.strip() for c_ in args.cons_colours.split(',') if c_.strip()]
    if len(_ccc) != 2 or not all(mpl.colors.is_color_like(c_) for c_ in _ccc):
        sys.exit(f'--cons-colours needs two colours separated by a comma, '
                 f'got {args.cons_colours!r}')
    _lo, _hi = (np.array(mpl.colors.to_rgb(c_)) for c_ in _ccc)
    if (mpl.colors.to_hex(_lo).lower(), mpl.colors.to_hex(_hi).lower()) != \
            (fs.CONSURF[0].lower(), fs.CONSURF[-1].lower()):     # the defaults keep ConSurf
        _wh = np.ones(3)
        fs.CONSURF = [mpl.colors.to_hex(_lo + (_wh - _lo) * k / 4) for k in range(5)] + \
                     [mpl.colors.to_hex(_wh + (_hi - _wh) * k / 4) for k in range(1, 5)]
PERLINE = max(20, args.per_line)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runlog
RPT = runlog.Report('03', model=MODEL)
with RPT.guard('read step 01-02 outputs', ok_detail=None, fatal=True):
    if not os.path.exists('run_config.json'):
        raise FileNotFoundError('run_config.json is missing: run 01_interface_analysis.py '
                                'first, in this same folder')
    CFG = json.load(open('run_config.json'))
_AXNOTE = (' · symmetry axis = z' if (CFG.get('group_order') or 1) > 1
           else ' · no symmetry: coordinates as deposited')
RPT.ok('read step 01-02 outputs', f'{CFG.get("n_chains")} chains, {CFG.get("point_group")}')
mpl.rcParams.update({'figure.dpi': 200, 'savefig.dpi': 600, 'font.size': 8,
                     'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 6, 'ytick.labelsize': 6,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'sans-serif', 'pdf.fonttype': 42,
                     'svg.fonttype': 'none'})
ONE = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E',
       'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F',
       'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V', 'MSE': 'M'}
# nucleotides keep their own one-letter form so a DNA/RNA chain reads as a sequence
ONE.update({n: n[-1].lower() for n in
            ('A', 'C', 'G', 'U', 'T', 'DA', 'DC', 'DG', 'DT', 'DU', 'I')})
# bound ligands named with --ligand-names in step 01 are labelled by that name
LIGNAME = dict(CFG.get('ligand_names') or {})
LIGCOL = dict(CFG.get('ligand_colours') or {})
# ligand pockets from step 01 (absent for models without ligands or older runs)
LIGRES = (pd.read_csv('ligand_residues.csv', dtype={'chain': str, 'lig_chain': str})
          if os.path.exists('ligand_residues.csv') and os.path.getsize('ligand_residues.csv') > 5
          else None)
LIGPOC = (pd.read_csv('ligand_pockets.csv', dtype={'chain': str})
          if os.path.exists('ligand_pockets.csv') and os.path.getsize('ligand_pockets.csv') > 5
          else None)
_LIG_DEFAULT = ['#8C6239', '#B5853F', '#5E4A3A', '#A0522D', '#7A6A55']


def lig_colour(code):
    if code in LIGCOL:
        return LIGCOL[code]
    codes = sorted(LIGRES.lig_resn.unique()) if LIGRES is not None else [code]
    return _LIG_DEFAULT[codes.index(code) % len(_LIG_DEFAULT)] if code in codes else _LIG_DEFAULT[0]


def lig_label(code):
    return LIGNAME.get(code, code)
ONE.update({k: v + ' ' for k, v in LIGNAME.items()})
CLSORD = ['charged', 'polar', 'aromatic', 'aliphatic', 'Gly / Pro', 'nucleotide',
          'ligand', 'other']
BLAB = {'salt': 'salt bridge', 'hbond': 'hydrogen bond',
        'stack': 'aromatic stacking', 'catpi': 'cation–π'}
LOWCONF = CFG.get('bond_confidence') in ('low', 'unknown')
# When no --resolution was given the confidence is 'unknown', and there is no number
# to quote; say so rather than printing 'None Å'.
LOWTXT = (f'tentative at {CFG["resolution"]} Å' if CFG.get('resolution')
          else 'tentative — resolution not given')


def env_str(env, per_line=12, sep='/'):
    """Chain list of a symmetry environment, wrapped onto as many lines as it needs.

    A homo-oligomer puts every copy in ONE environment, so this list can be 36 chains
    long. Written on a single line it runs off the figure and over its neighbours;
    wrapping keeps the information instead of truncating it."""
    ch = list(env)
    return '\n'.join(sep.join(ch[i:i + per_line]) for i in range(0, len(ch), per_line))


def env_tag(env, lim=8):
    """One-line form, for a running headline that cannot grow downwards."""
    ch = list(env)
    return '/'.join(ch) if len(ch) <= lim else f'{ch[0]}…{ch[-1]}'

GEO = pd.read_csv('chain_geometry.csv').set_index('chain')
if args.flip_axis:
    # 180 degrees about the frame x axis: y -> -y, z -> -z, so theta -> -theta. The renders
    # get the same turn through frame_rotation below (rows are the frame axes).
    GEO['z'] = -GEO['z']
    GEO['theta'] = -GEO['theta']
    if CFG.get('frame_rotation') is not None:
        CFG['frame_rotation'] = (np.diag([1.0, -1.0, -1.0])
                                 @ np.asarray(CFG['frame_rotation'], float)).tolist()
    RPT.ok('flip axis', 'model shown upside down (180 degrees about the frame x axis)')
S = pd.read_csv('interfaces_summary.csv')
# MAIN vs SECONDARY contacts. A contact is MAIN when it is at least half the size of the largest
# contact of either chain it joins, SECONDARY otherwise. In the crystal benchmark
# (benchmarks/reference_v2) main interfaces are never below 239 A^2 per side and 12 % have
# Sc < 0.50, while secondary ones (smaller contacts of rings and tetramers) are 30 % below
# 239 A^2 and 48 % loose: a small or loose SECONDARY contact is expected in a real assembly.
_chmax = pd.concat([S[['c1', 'area']].rename(columns={'c1': 'ch'}),
                    S[['c2', 'area']].rename(columns={'c2': 'ch'})]).groupby('ch').area.max()
S['rel_to_largest'] = np.maximum(S.area / S.c1.map(_chmax), S.area / S.c2.map(_chmax)).round(3)
S['contact_role'] = np.where(S.rel_to_largest >= 0.5, 'main', 'secondary')
ROLE_MS = {'main': dict(marker='o'), 'secondary': dict(marker='o')}


def role_scatter(ax_, x, y, cats, roles, s=16, zorder=4):
    """Model contacts: MAIN filled in the category colour, SECONDARY open (category-coloured ring)."""
    x, y, cats, roles = map(np.asarray, (x, y, cats, roles))
    m = roles == 'main'
    if m.any():
        ax_.scatter(x[m], y[m], s=s, color=[CATCOL[c] for c in cats[m]], edgecolor='white',
                    linewidth=0.4, zorder=zorder)
    if (~m).any():
        ax_.scatter(x[~m], y[~m], s=s * 0.9, facecolor='white',
                    edgecolor=[CATCOL[c] for c in cats[~m]], linewidth=1.0, zorder=zorder)


ROLE_HANDLES = [mpl.lines.Line2D([], [], marker='o', ls='', ms=4.2, mfc='#555555', mec='white',
                                 mew=0.4, label='main contact'),
                mpl.lines.Line2D([], [], marker='o', ls='', ms=4.0, mfc='white', mec='#555555',
                                 mew=1.0, label='secondary contact (< ½ of the largest)')]
REF_MAIN, REF_SEC = '#8DB3DA', '#E8C04A'     # reference interfaces: main blue, secondary yellow
ENV = pd.read_csv('footprints_by_environment.csv')
SS = pd.read_csv('secondary_structure.csv')
ORBC = pd.read_csv('interface_orbit_chemistry.csv')
AR = pd.read_csv('aromatic_interactions.csv')
B = pd.read_csv('interface_bonds.csv')
BUDG = pd.read_csv('subunit_budget.csv')
COMP = pd.read_csv('interface_composition_by_category.csv', index_col=0)
DEN = pd.read_csv('interaction_density_by_category.csv', index_col=0)

# two entities may share a name (parts of one molecule matched to the same FASTA record)
ENTS = list(dict.fromkeys(e['name'] for e in CFG['entities']))
PALS = fs.assign_palettes(ENTS)
_cfgcol = CFG.get('colours') or {}
for _k, _v in _cfgcol.items():                     # colours from the --proteins FASTA
    try:
        if _k in PALS:
            PALS[_k] = fs.family_from_hex(_v, _k)
    except Exception as _exc:
        RPT.default('protein colours', f'{_k}: colour {_v} could not be used ({_exc}); default')
if _cfgcol and not RPT._has('protein colours'):
    RPT.ok('protein colours', 'from the FASTA: ' + ', '.join(f'{k} {v}' for k, v in _cfgcol.items()))
if args.colours:                                   # user-pinned colours, by protein name
    for item in args.colours.split(','):
        if '=' not in item:
            continue
        k, v = item.split('=', 1)
        k = k.strip()
        if k in PALS:
            PALS[k] = fs.family_from_hex(v, k)
        else:
            RPT.default('protein colours (--colours)',
                      f'no protein called {k!r} (known: {", ".join(ENTS)}); default kept')
            print(f'  --colours: no protein called {k!r}; known: {", ".join(ENTS)}', flush=True)
PAL = {e: PALS[e]['pal'] for e in ENTS}
DARK = {e: PALS[e]['dark'] for e in ENTS}
HOMO = len(ENTS) == 1
PARTKEY = 'pctg' if HOMO else 'pfam'
CATS = list(S.groupby('ctg').area.sum().sort_values(ascending=False).index)
if HOMO:                                   # colour by interface, not by partner protein
    base = PALS[ENTS[0]]
    PARTCOL = {c: fs.shade_of(base, i, len(CATS)) for i, c in enumerate(CATS)}
else:
    PARTCOL = dict(PAL)
CATCOL = {}
for c in CATS:
    first = next((e for e in ENTS if c.startswith(e)), ENTS[0])
    sibs = [x for x in CATS if x.startswith(first)]
    CATCOL[c] = fs.shade_of(PALS[first], sibs.index(c), len(sibs))
SSc = SS.set_index(['chain', 'resi']).ss if len(SS) else pd.Series(dtype=object)
Bk = B.set_index(['c1', 'c2']).sort_index()
ARk = AR.set_index(['c1', 'c2']).sort_index() if len(AR) else None
prot = dict(zip(GEO.index, GEO.entity_name))
env_of = dict(zip(GEO.index, GEO.environment))
# Subunit colours: each symmetry environment (a chain, or a set of symmetry copies) gets a
# shade of its molecule's colour -- the scheme of the contact-topology plot -- so partner
# segments can say WHICH subunit buries a surface, e.g. which strand of a DNA.
ENVORD, ENVCOL, ENVLAB = [], {}, {}
for _e in ENTS:
    _mine = sorted({env_of[c] for c in GEO.index if GEO.loc[c, 'entity_name'] == _e})
    for _i, _x in enumerate(_mine):
        ENVORD.append(_x)
        ENVCOL[_x] = fs.shade_of(PALS[_e], _i, len(_mine))
        ENVLAB[_x] = f'{_e} {env_tag(_x)}' if len(_mine) > 1 else _e
ENV_ENT = {x: GEO.loc[x[0], 'entity_name'] for x in ENVORD}
_split = any(sum(1 for x in ENVORD if ENV_ENT[x] == e) > 1 for e in ENTS)
SUB_BUDGET = args.partner_colours != 'molecule' and _split
# Small models (<= 8 chains): the budgets go by CHAIN, rows and partner segments alike, as the
# renders do. Symmetry copies are still replicates, but a chain-by-chain budget shows them side
# by side and says which copy holds a ligand that breaks the symmetry (indinavir in 1HSG).
_NCH = sum(1 for c in GEO.index if c in prot)
CHAIN_BUDGET = (args.partner_colours == 'chain'
                or (args.partner_colours == 'auto' and _NCH <= 8))
SUB_FOOT = (not HOMO and _split and 'penv' in ENV.columns
            and (args.partner_colours == 'subunit'
                 or (args.partner_colours in ('auto', 'chain') and len(ENVORD) <= 6)))
if SUB_FOOT:
    PARTKEY = 'penv'
    PARTCOL = dict(ENVCOL)
PARTLAB = dict(ENVLAB) if SUB_FOOT else {}
# buried area of every chain, split by partner subunit (both directions of each pair)
_bp = [(r.c1, env_of[r.c2], r.area) for r in S.itertuples()] + \
      [(r.c2, env_of[r.c1], r.area) for r in S.itertuples()]
BPE = (pd.DataFrame(_bp, columns=['chain', 'penv', 'area'])
       .pivot_table(index='chain', columns='penv', values='area', aggfunc='sum')
       .reindex(index=list(GEO.index), columns=ENVORD).fillna(0.0))
_out = BPE.copy(); _out.columns = [ENVLAB[x] for x in BPE.columns]
_out.insert(0, 'environment', [env_of[c] for c in _out.index])
_out.insert(1, 'molecule', [GEO.loc[c, 'entity_name'] for c in _out.index])
_out.to_csv('subunit_budget_by_partner_subunit.csv', index_label='chain')
if CHAIN_BUDGET:
    BKEYS, BCOL, BLAB_ = [], {}, {}
    for _e in ENTS:
        _mine = [c for c in GEO.index if prot.get(c) == _e]
        for _i, _c in enumerate(_mine):
            BKEYS.append(_c)
            BCOL[_c] = fs.shade_of(PALS[_e], _i, len(_mine))
            BLAB_[_c] = f'{_e} {_c}' if len(_mine) > 1 else _e
    _bpc = [(r.c1, r.c2, r.area) for r in S.itertuples()] + \
           [(r.c2, r.c1, r.area) for r in S.itertuples()]
    BUD = (pd.DataFrame(_bpc, columns=['chain', 'pch', 'area'])
           .pivot_table(index='chain', columns='pch', values='area', aggfunc='sum')
           .reindex(index=list(GEO.index), columns=BKEYS).fillna(0.0))
    BUD.columns = list(BUD.columns)
    KEY_ENT = {c: prot[c] for c in BKEYS}
elif SUB_BUDGET:
    BKEYS, BCOL, BLAB_ = ENVORD, ENVCOL, ENVLAB
    BUD = BPE
    KEY_ENT = dict(ENV_ENT)
else:
    KEY_ENT = {e: e for e in ENTS}
    BKEYS, BCOL, BLAB_ = ENTS, PAL, {e: e for e in ENTS}
    BUD = BPE.T.groupby(lambda x: ENV_ENT[x]).sum().T.reindex(columns=ENTS).fillna(0.0)
# Bound ligands in the budget. A ligand belongs to its own chain, so the interface tables never
# count its pocket. Here each subunit gets one more segment per ligand (the area its residues
# lose to that ligand, from ligand_residues.csv), and each ligand gets a row of its own: the
# ligand's buried area (ligand_pockets.csv) split over the subunits that bury it, in proportion
# to the area each of them gives up to the ligand. Mean per ligand copy.
BKEYS, BCOL, BLAB_ = list(BKEYS), dict(BCOL), dict(BLAB_)
LIGROWS = {}                                 # ligand code -> partner key -> area (mean per copy)
LIGNCOPY = {}
LIGRLAB = {}                                 # row label of each (ligand, owner) row
LIGSEGS = {}                                 # (ligand, owner) -> [(key, area, colour, tag)]
if LIGRES is not None and len(LIGRES):
    _keyof = ((lambda c: c) if CHAIN_BUDGET else
              (lambda c: env_of[c]) if SUB_BUDGET else (lambda c: prot[c]))
    _lr = LIGRES[LIGRES.chain.isin(BUD.index)]
    _codes = sorted(_lr.lig_resn.unique())
    _lb_rows = []
    for _code in _codes:
        _k = f'lig:{_code}'
        BUD[_k] = (_lr[_lr.lig_resn == _code].groupby('chain').dsasa.sum()
                   .reindex(BUD.index).fillna(0.0))
        BKEYS.append(_k); BCOL[_k] = lig_colour(_code); BLAB_[_k] = f'{lig_label(_code)} (ligand)'
        # one row per ligand AND the subunit that owns it: haem in Hb alpha and haem in Hb beta
        # sit in different pockets and are not averaged together
        _acc, _n = collections.defaultdict(lambda: collections.defaultdict(float)), \
            collections.Counter()
        for (_lc, _li), _g in _lr[_lr.lig_resn == _code].groupby(['lig_chain', 'lig_resi']):
            _own = _keyof(_lc) if _lc in env_of else None
            _lb = None
            if LIGPOC is not None:
                _m = LIGPOC[(LIGPOC.chain == _lc) & (LIGPOC.resi == _li) & (LIGPOC.resn == _code)]
                if len(_m):
                    _lb = float(_m.ligand_buried.iloc[0])
            _w = _g.groupby('chain').dsasa.sum()
            if _lb is None or _w.sum() <= 0:
                continue
            _n[_own] += 1
            for _c, _v in _w.items():
                _acc[_own][(_keyof(_c), _c == _lc)] += _lb * _v / _w.sum()
                _lb_rows.append((_code, lig_label(_code), _lc, _li, _c, env_of[_c],
                                 prot[_c], round(_lb * _v / _w.sum(), 1)))
        _owners = [o for o in BKEYS if o in _n] + [o for o in _n if o not in BKEYS]
        for _o in _owners:
            _lab = (f'{lig_label(_code)} (ligand)\nin {BLAB_.get(_o, _o)}'
                    if len(_owners) > 1 and _o is not None else f'{lig_label(_code)}\n(ligand)')
            _a = {k: v / _n[_o] for k, v in _acc[_o].items()}
            _tot = collections.defaultdict(float)
            for (_k, _own_c), _v in _a.items():
                _tot[_k] += _v
            LIGROWS[(_code, _o)] = dict(_tot)
            # segments: the ligand's own chain first, then other chains; where both belong to
            # the same partner key (e.g. the two chains of a homodimer around a shared site),
            # the other chain is drawn in a lighter shade and the two are labelled
            _sg = []
            for _k in [k for k in BKEYS if k in _tot] + [k for k in _tot if k not in BKEYS]:
                _both = (_k, True) in _a and (_k, False) in _a
                for _oc in (True, False):
                    if (_k, _oc) in _a:
                        _col = BCOL.get(_k, '#BDBDBD')
                        if _both and not _oc:
                            _col = fs.lighten(_col, 0.45) if hasattr(fs, 'lighten') else \
                                mpl.colors.to_hex(0.55 * np.array(mpl.colors.to_rgb(_col)) + 0.45)
                        _sg.append((_k, _a[(_k, _oc)], _col,
                                    ('own chain' if _oc else 'other chain') if _both else None))
            LIGSEGS[(_code, _o)] = _sg
            LIGNCOPY[(_code, _o)] = _n[_o]
            LIGRLAB[(_code, _o)] = _lab
    if _lb_rows:
        pd.DataFrame(_lb_rows, columns=['ligand', 'ligand_name', 'lig_chain', 'lig_resi',
                                        'buried_by_chain', 'environment', 'molecule',
                                        'ligand_area_buried']
                     ).to_csv('ligand_burial_by_partner.csv', index=False)
    _sl = BUD[[f'lig:{c}' for c in _codes]].copy()
    _sl.columns = [lig_label(c) for c in _codes]
    _sl.insert(0, 'environment', [env_of[c] for c in _sl.index])
    _sl.insert(1, 'molecule', [prot[c] for c in _sl.index])
    _sl.to_csv('subunit_ligand_burial.csv', index_label='chain')
# ONE colour per chain for every figure and script that colours whole chains or chain nodes
# (budgets, contact topology, interaction networks, renders, ChimeraX): with <= 8 chains each
# chain has its own shade of its molecule colour; above that, the shade of its symmetry
# environment. Change the rule HERE, nowhere else.
CHAINCOL, CHAINLAB = {}, {}
for _c in GEO.index:
    if _c not in prot:
        continue
    if CHAIN_BUDGET:
        CHAINCOL[_c], CHAINLAB[_c] = BCOL[_c], BLAB_[_c]
    else:
        CHAINCOL[_c] = ENVCOL.get(env_of[_c], PAL.get(prot[_c], '#999999'))
        CHAINLAB[_c] = ENVLAB.get(env_of[_c], prot[_c])
THIN_BUDGET = (CHAIN_BUDGET or SUB_BUDGET) and \
    len(set(KEY_ENT.get(k) for k in BKEYS if k in KEY_ENT)) < len([k for k in BKEYS if k in KEY_ENT])
# rows of the budget panels: chains, or symmetry environments / molecules
def BROW_MEMBERS(e, by='env'):
    if CHAIN_BUDGET:
        return [e]
    return [c for c in BUD.index if (env_of[c] if by == 'env' else prot[c]) == e]
REP = S.sort_values('area', ascending=False).groupby('orbit').first().reset_index()

p = MMCIFParser(QUIET=True) if MODEL.lower().endswith(('.cif', '.mmcif')) else PDBParser(QUIET=True)
model = p.get_structure('m', MODEL)[0]
# bound ligands kept by step 01: their heavy atoms, for the 3D renders
_LIGSET = set(CFG.get('ligand_resn') or [])
LIGXYZ = collections.defaultdict(list)
LIGINST = []                     # (code, chain, resi, centroid) of every bound ligand copy
for ch in model:
    for r in list(ch):
        if r.id[0] != ' ':
            _nm = r.get_resname().strip().upper()
            if _nm in _LIGSET:
                _xyz = [a.coord for a in r if (a.element or '').upper() not in ('H', 'D')]
                LIGXYZ[_nm].extend(_xyz)
                if _xyz:
                    LIGINST.append((_nm, ch.id, r.id[1], np.mean(np.asarray(_xyz, float), axis=0)))
            ch.detach_child(r.id); continue
        for a in [a for a in r if a.element == 'H']:
            r.detach_child(a.get_id())
for ch in list(model):
    if len(list(ch)) == 0:
        model.detach_child(ch.id)
coords = {c.id: {r.id[1]: np.array([a.coord for a in r]) for r in c} for c in model}


# ------------------------------------------------------------------ conservation (optional)
def load_conservation(path):
    """Read per-residue conservation, either a ConSurf .grades file or a simple table.

    Returns {protein_name: {resi: grade 1-9}} plus the raw scores. A ConSurf run is done
    on one protein, so an unlabelled file is applied to every protein whose numbering it
    covers; a 'protein' column overrides that.
    """
    if path is None:
        return {}, {}
    grades, scores = {}, {}
    txt = open(path, encoding='utf-8', errors='replace').read()
    rows = []
    try:                                           # a table with a header we recognise
        sep = '\t' if txt.count('\t') > txt.count(',') else ','
        T = pd.read_csv(path, sep=sep, comment='#')
        cols = {c.lower().strip(): c for c in T.columns}
        rc = next((cols[k] for k in ('resi', 'pos', 'position', 'residue') if k in cols), None)
        sc = next((cols[k] for k in ('grade', 'score', 'conservation', 'cons') if k in cols), None)
        pc = next((cols[k] for k in ('protein', 'entity', 'chain') if k in cols), None)
        if rc and sc:
            for _, r in T.iterrows():
                rows.append((str(r[pc]) if pc else None, int(r[rc]), float(r[sc])))
    except Exception:
        pass
    if not rows:                                   # ConSurf .grades: POS SEQ 3LATOM SCORE COLOR
        for line in txt.split('\n'):
            m = re.match(r'\s*(\d+)\s+(\w)\s+\S+\s+(-?[\d.]+)\s+(\d)', line)
            if m:
                rows.append((None, int(m.group(1)), float(m.group(4))))
    if not rows:
        print(f'  --conservation: could not read {path}; skipping', flush=True)
        return {}, {}
    hi = max(v for _, _, v in rows)
    lo = min(v for _, _, v in rows)
    for pname, resi, v in rows:
        g = int(round(v)) if 1 <= hi <= 9 and lo >= 1 else \
            int(round(1 + 8 * (v - lo) / (hi - lo))) if hi > lo else 5
        targets = [pname] if pname in ENTS else ENTS
        for t in targets:
            grades.setdefault(t, {})[resi] = min(9, max(1, g))
            scores.setdefault(t, {})[resi] = v
    src = 'ConSurf grades' if not any(p for p, _, _ in rows) else 'table'
    print(f'  conservation loaded from {path} ({src}, {len(rows)} residues)', flush=True)
    return grades, scores



# --------------------------------------------------- conservation from an alignment
def read_fasta(path):
    seqs, name, buf = [], None, []
    for line in open(path, encoding='utf-8', errors='replace'):
        line = line.rstrip('\n\r')
        if line.startswith('>'):
            if name is not None:
                seqs.append((name, ''.join(buf)))
            name, buf = line[1:].strip(), []
        elif line.strip():
            buf.append(line.strip())
    if name is not None:
        seqs.append((name, ''.join(buf)))
    return seqs


def grades_from_msa(path):
    """Per-site conservation grades 1-9 from an aligned FASTA, reference = first sequence.

    Sequences are weighted by the Henikoff & Henikoff (1994) position-based scheme, so a
    pile of near-identical homologs does not masquerade as conservation. Each column is
    then scored by 1 - H/Hmax, where H is the weighted Shannon entropy over the 20 amino
    acids, and columns are binned into 9 grades by rank, as ConSurf does with its rates.

    This is not ConSurf. ConSurf estimates an evolutionary RATE with Rate4Site under an
    explicit substitution model and a phylogeny; entropy is a cruder, model-free proxy.
    The two correlate well but are not interchangeable, and the grades here must not be
    reported as ConSurf grades.
    """
    seqs = path if isinstance(path, list) else read_fasta(path)
    if len(seqs) < 2:
        print(f'  --msa: {path} holds fewer than 2 sequences; skipping', flush=True)
        return None
    L = len(seqs[0][1])
    if any(len(s) != L for _, s in seqs):
        print(f'  --msa: {path} is not aligned (unequal lengths); skipping', flush=True)
        return None
    AA = 'ACDEFGHIKLMNPQRSTVWY'
    M = np.array([[c.upper() for c in s] for _, s in seqs])
    # Henikoff weights: a residue in a column with few distinct types counts for less
    w = np.zeros(len(seqs))
    for j in range(L):
        col = M[:, j]
        keep = np.isin(col, list(AA))
        if keep.sum() < 2:
            continue
        types, counts = np.unique(col[keep], return_counts=True)
        share = {t: 1.0 / (len(types) * c) for t, c in zip(types, counts)}
        for i in np.where(keep)[0]:
            w[i] += share[col[i]]
    w = w / w.sum() if w.sum() > 0 else np.full(len(seqs), 1.0 / len(seqs))
    hmax = np.log(len(AA))
    score, gapfrac = np.zeros(L), np.zeros(L)
    for j in range(L):
        col = M[:, j]
        keep = np.isin(col, list(AA))
        gapfrac[j] = 1.0 - keep.mean()
        if keep.sum() == 0:
            score[j] = np.nan
            continue
        ww = w[keep] / w[keep].sum()
        p = np.array([ww[col[keep] == a].sum() for a in AA])
        p = p[p > 0]
        score[j] = 1.0 - (-(p * np.log(p)).sum()) / hmax
    # a column that is mostly gaps carries little information: damp it
    score = score * (1.0 - gapfrac) ** 0.5
    ref = M[0]
    pos = [j for j in range(L) if ref[j] in AA]
    vals = np.array([score[j] for j in pos], float)
    ok = np.isfinite(vals)
    gr = np.full(len(vals), 5, int)
    if ok.sum() >= 9:
        ranks = np.argsort(np.argsort(vals[ok]))
        gr[ok] = np.clip((ranks * 9 // ok.sum()) + 1, 1, 9)
    print(f'  conservation computed from {path}: {len(seqs)} sequences, '
          f'{len(pos)} reference positions (entropy-based grades, NOT ConSurf)', flush=True)
    return list(gr)


def read_alignment(path):
    """[(name, aligned sequence)] from aligned FASTA, A3M, Clustal or Stockholm.

    A3M (ColabFold, HHblits) marks insertions relative to the query in lower case; those
    are dropped so every row has the query's columns. Clustal and Stockholm are read with
    Bio.AlignIO when the file does not look like FASTA."""
    head = open(path, encoding='utf-8', errors='replace').read(2000).lstrip()
    if head.startswith('>'):
        seqs = [(n, s) for n, s in read_fasta(path) if not n.startswith('#')]
        if seqs and len({len(s) for _, s in seqs}) > 1 and any(
                c.islower() for _, s in seqs[1:] for c in s):
            seqs = [(n, ''.join(c for c in s if not c.islower() and c != '.'))
                    for n, s in seqs]
        return seqs
    from Bio import AlignIO
    for fmt in ('stockholm', 'clustal', 'phylip-relaxed'):
        try:
            aln = AlignIO.read(path, fmt)
            return [(r.id, str(r.seq)) for r in aln]
        except Exception:
            continue
    return []


def _model_seq(entity):
    """(one-letter sequence, residue numbers) of `entity`: the union, by residue number,
    of all its chains, so a molecule modelled in pieces (e.g. two halves of one DNA, or a
    protein split over two chains) maps onto its alignment as a whole."""
    from Bio.SeqUtils import seq1
    seen = {}
    for c in GEO.index:
        if prot[c] == entity:
            for r in model[c]:
                if r.id[0] == ' ' and r.id[1] not in seen:
                    seen[r.id[1]] = r.get_resname()
    nums = sorted(seen)
    return ''.join(seq1(seen[n]) for n in nums), nums


def _map_reference(ref, mseq):
    """{index in ref: index in mseq} from a global alignment with free end gaps, plus the
    identity over aligned pairs. A full-length reference against a model with missing
    termini or loops maps correctly instead of being shifted."""
    from Bio import Align
    from Bio.Align import substitution_matrices
    al = Align.PairwiseAligner()
    al.mode = 'global'
    al.substitution_matrix = substitution_matrices.load('BLOSUM62')
    al.open_gap_score, al.extend_gap_score = -10, -0.5
    try:                                   # Biopython >= 1.85 names
        al.end_insertion_score = 0.0
        al.end_deletion_score = 0.0
    except AttributeError:                 # older Biopython
        al.target_end_gap_score = al.query_end_gap_score = 0.0
    clean = lambda s: ''.join(c if c in 'ACDEFGHIKLMNPQRSTVWY' else 'X' for c in s.upper())
    a = al.align(clean(ref), clean(mseq))[0]
    mp, same = {}, 0
    for (r0, r1), (m0, m1) in zip(*a.aligned):
        for k in range(r1 - r0):
            mp[r0 + k] = m0 + k
            same += ref[r0 + k].upper() == mseq[m0 + k]
    return mp, (same / len(mp) if mp else 0.0)


def apply_msa(spec):
    """Map --msa grades onto residue numbers, per protein, through a sequence alignment."""
    out = {}
    if not spec:
        if not args.conservation:
            RPT.skip('conservation', 'no alignment given (--msa or --conservation): '
                                     'footprints drawn without a conservation track')
        else:
            RPT.ok('conservation', f'from {os.path.basename(args.conservation)}')
        return out
    items = []
    for part in spec.split(','):
        if '=' in part:
            k, v = part.split('=', 1)
            items.append((k.strip(), v.strip()))
        else:
            items.append((None, part.strip()))
    notes, bad = [], []
    for pname, path in items:
        try:
            if not os.path.exists(path):
                bad.append(f'{path}: file not found'); continue
            seqs = read_alignment(path)
            if len(seqs) < 2 or len({len(s) for _, s in seqs}) > 1:
                bad.append(f'{os.path.basename(path)}: not an alignment of >= 2 sequences '
                           'of equal length'); continue
            gr = grades_from_msa(seqs)            # no temporary file in the folder
            if gr is None:
                bad.append(f'{os.path.basename(path)}: could not be scored'); continue
            ref = ''.join(c for c in seqs[0][1] if c.upper() in 'ACDEFGHIKLMNPQRSTVWY')
            cands = [pname] if pname in ENTS else ENTS
            best = None
            for e in cands:
                mseq, rn = _model_seq(e)
                if not mseq:
                    continue
                mp, ident = _map_reference(ref, mseq)
                cover = len(mp) / max(len(mseq), 1)
                score = ident * cover
                if best is None or score > best[0]:
                    best = (score, e, mp, rn, ident, cover)
            if best is None or best[4] < 0.30 or best[5] < 0.50:
                why = (f'best match {best[1]} at {100*best[4]:.0f} % identity over '
                       f'{100*best[5]:.0f} % of the model' if best else 'no protein to match')
                bad.append(f'{os.path.basename(path)}: first sequence does not match the '
                           f'model ({why})'); continue
            _, e, mp, rn, ident, cover = best
            if pname and pname not in ENTS:
                notes.append(f'"{pname}" is not a protein name in this run; matched by '
                             f'sequence to {e}')
            out[e] = {int(rn[mp[k]]): int(gr[k]) for k in mp if k < len(gr)}
            notes.append(f'{e}: {len(seqs)} sequences, {len(out[e])} residues graded '
                         f'({100*ident:.0f} % identity to the model)')
        except Exception as ex:
            bad.append(f'{os.path.basename(path)}: {type(ex).__name__}: {ex}')
    if out and not bad:
        RPT.ok('conservation', '; '.join(notes) + ' — entropy grades, not ConSurf')
    elif out:
        RPT.warn('conservation', '; '.join(notes) + '. NOT used: ' + '; '.join(bad))
    else:
        RPT.fail('conservation', 'no alignment could be used, plotted without conservation: '
                 + '; '.join(bad))
    return out


CONS, CONSRAW = load_conservation(args.conservation)
RES_ALL = pd.read_csv('interface_residues.csv')
SOLV = {}
if 'dg_solv' in RES_ALL.columns:
    _per = RES_ALL.groupby(['chain', 'resi']).dg_solv.sum()
    for _e in ENTS:
        _chs = [c for c in GEO.index if prot[c] == _e]
        _d = collections.defaultdict(float)
        for _c in _chs:
            if _c in _per.index.get_level_values(0):
                for _r, _v in _per.loc[_c].items():
                    _d[int(_r)] += _v / len(_chs)
        SOLV[_e] = dict(_d)

for _ent, _g in apply_msa(args.msa).items():
    CONS.setdefault(_ent, _g)        # an explicit .grades file always wins



MUTED = '#8A8A8A'


def sc_size(area):
    """Marker AREA in points^2 for an interface of that buried area, used by both the
    scatter and its size key so the legend circles are literally to scale."""
    return np.clip(np.asarray(area, float) / 16.0, 8.0, 112.0)


def tidy(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#AAAAAA')
    ax.tick_params(colors='#666666')


def _wrap(t, width=18):
    """Break a long label after '–', '/', '_' or a space so user-chosen protein names of any
    length stay inside their axes. Labels that already have line breaks are left alone."""
    if not isinstance(t, str) or len(t) <= width or '$' in t:
        return t
    if '\n' in t:
        return '\n'.join(_wrap(x, width) for x in t.split('\n'))
    toks = re.findall(r'[^–/_ ]+[–/_ ]?|[–/_ ]', t)
    lines, cur = [], ''
    for tok in toks:
        if cur and len(cur) + len(tok.rstrip()) > width:
            lines.append(cur.rstrip()); cur = ''
        cur += tok
    if cur.strip():
        lines.append(cur.rstrip())
    return '\n'.join(lines)


def fit_labels(fig):
    """Wrap over-long tick labels and legend entries in every axes of `fig`."""
    fig.canvas.draw()
    for ax in fig.axes:
        for an in ('x', 'y'):
            labs = getattr(ax, f'get_{an}ticklabels')()
            texts = [t.get_text() for t in labs]
            if not any(len(t) > 18 and '$' not in t for t in texts):
                continue
            props = [(t.get_color(), t.get_fontsize(), t.get_rotation(), t.get_ha(),
                      t.get_rotation_mode()) for t in labs]
            getattr(ax, f'set_{an}ticks')(getattr(ax, f'get_{an}ticks')())
            new = getattr(ax, f'set_{an}ticklabels')([_wrap(t) for t in texts])
            for t, (c, fsz, rot, ha, rm) in zip(new, props):
                t.set_color(c); t.set_fontsize(fsz); t.set_rotation(rot)
                t.set_ha(ha); t.set_rotation_mode(rm); t.set_linespacing(1.05)
        lg = ax.get_legend()
        for leg in ([lg] if lg else []):
            for t in leg.get_texts():
                t.set_text(_wrap(t.get_text(), 26))
    for leg in getattr(fig, 'legends', []):
        if getattr(leg, '_interacct_header', False):
            continue
        for t in leg.get_texts():
            t.set_text(_wrap(t.get_text(), 26))
    # A legend in the right-hand column can still run off the canvas with a long protein
    # name: measure it and wrap narrower until it fits.
    W = fig.get_size_inches()[0] * fig.dpi
    for leg in getattr(fig, 'legends', []):
        if getattr(leg, '_interacct_header', False):
            continue
        for width in (20, 16, 13, 10):
            fig.canvas.draw()
            if leg.get_window_extent().x1 <= W - 2:
                break
            for t in leg.get_texts():
                t.set_text(_wrap(t.get_text().replace('\n', ''), width))


def _report_text_clashes(fig, name):
    """Development check (INTERACCT_CHECK_TEXT=1): list pairs of text items whose boxes
    overlap on the page. Text of hidden axes is skipped, and tick labels are compared only
    with text that is not a tick label of the same axes (rotated tick labels have
    overlapping boxes without overlapping letters)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ticks = {}
    for ax_ in fig.axes:
        for t_ in ax_.xaxis.get_ticklabels(which='both') + ax_.yaxis.get_ticklabels(which='both'):
            ticks[id(t_)] = ax_
    items = []
    for t_ in fig.findobj(mpl.text.Text):
        s_ = t_.get_text().strip()
        if not s_ or not t_.get_visible() or t_.get_alpha() == 0:
            continue
        ax_ = ticks.get(id(t_), t_.axes)
        if id(t_) in ticks:
            if not ax_.get_visible() or not ax_.axison:
                continue
            axis_ = ax_.xaxis if any(t_ is q for q in ax_.xaxis.get_ticklabels(which='both')) \
                else ax_.yaxis
            if not axis_.get_visible():
                continue
        elif ax_ is not None and not ax_.get_visible():
            continue
        try:
            bb = t_.get_window_extent(r)
        except Exception:
            continue
        if bb.width < 1 or bb.height < 1:
            continue
        items.append((t_, s_, bb.expanded(0.98, 0.94), ticks.get(id(t_))))
    hits = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if a[3] is not None and a[3] is b[3]:
                continue
            if a[2].overlaps(b[2]):
                hits.append((a[1][:40], b[1][:40]))
    for a, b in hits:
        print(f'  TEXT CLASH in {name}: {a!r} <> {b!r}', flush=True)


def save(fig, name):
    try:
        fit_labels(fig)
    except Exception:
        pass                                   # cosmetic only: never block a figure
    try:
        _place_letters(fig)
    except Exception as _e:
        print(f'  panel letters failed on {name}: {_e}', flush=True)
    if os.environ.get('INTERACCT_CHECK_TEXT'):
        try:
            _report_text_clashes(fig, name)
        except Exception as _e:
            print(f'  text check failed on {name}: {_e}', flush=True)
    fig.savefig(name + '.png', dpi=600); fig.savefig(name + '.pdf'); plt.close(fig)
    print('wrote', name, flush=True)


# ---------------------------------------------------------------- page header
# Every multi-panel figure shares one layout: a figure title at the top left, the legend
# laid out as groups in columns directly under it (as in the footprint figures), then the
# panels. Panel letters sit at the left edge of the tick labels and each panel title starts
# just right of its y axis.
TITLE_FS = 8.5
_BLANK = mpl.patches.Patch(fc='none', ec='none', label=' ')


def group_title(t):
    """A legend row that is only a bold group heading."""
    return mpl.patches.Patch(fc='none', ec='none',
                             label=r'$\bf{' + t.replace(' ', r'\ ') + '}$')


def align_group_titles(leg):
    """Start bold group headings at the left edge of the swatches, not of the text."""
    try:
        for col in leg._legend_handle_box.get_children():
            for row in col.get_children():
                kids = row.get_children()
                if len(kids) >= 2 and kids[1]._text.get_text().startswith('$\\bf{'):
                    kids[0].width = 0
                    row.sep = 0
    except Exception:
        pass                                       # cosmetic only


def grouped_legend(fig, groups, x0, y_top, maxrows=5, fontsize=6.2):
    """groups = [(heading, [handles])]. Each group fills columns of at most `maxrows`
    entries under its heading; returns the legend (or None if there is nothing to show)."""
    cols = []
    for head, hs in groups:
        hs = list(hs)
        if not hs:
            continue
        for k in range(0, len(hs), maxrows):
            cols.append([group_title(head) if k == 0 else _BLANK] + hs[k:k + maxrows])
    if not cols:
        return None
    rows = max(len(c) for c in cols)
    h = [x for c in cols for x in (c + [_BLANK] * (rows - len(c)))]
    lg = fig.legend(handles=h, frameon=False, fontsize=fontsize, loc='upper left',
                    ncol=len(cols), bbox_to_anchor=(x0, y_top), handlelength=1.0,
                    columnspacing=1.6, handletextpad=0.4, labelspacing=0.30)
    align_group_titles(lg)
    lg._interacct_header = True                   # sized by add_header: never re-wrapped
    return lg


def add_header(fig, title, groups=(), x0=None, maxrows=5, gap_in=0.34):
    """Put a figure title and a grouped legend above every axes of `fig`, growing the
    canvas at the top so the panels keep their size in inches."""
    W, H = fig.get_size_inches()
    vis = [a for a in fig.axes if a.get_visible()]
    if x0 is None:
        x0 = min(a.get_position().x0 for a in vis) if vis else 0.08
    # the legend may be too wide for the page: allow more rows per column until it fits
    fig.canvas.draw()
    lg = None
    for mr in range(maxrows, 13):
        if lg is not None:
            lg.remove()
        lg = grouped_legend(fig, groups, x0, 0.99, maxrows=mr)
        if lg is None:
            break
        fig.canvas.draw()
        if lg.get_window_extent().x1 <= W * fig.dpi - 4:
            break
    leg_h = lg.get_window_extent().height / fig.dpi if lg is not None else 0.0
    head = 0.28 + (leg_h if lg is not None else 0.0) + gap_in
    top_now = (1 - max(a.get_position().y1 for a in vis)) * H if vis else 0.0
    H2 = H + head - top_now
    s = H / H2
    fig.set_size_inches(W, H2)
    for a in fig.axes:
        p = a.get_position()
        a.set_position([p.x0, p.y0 * s, p.width, p.height * s])
    for t in fig.texts:
        if t.get_transform() == fig.transFigure:
            x_, y_ = t.get_position()
            t.set_position((x_, y_ * s))
    for g in fig.legends:
        if g is lg:
            continue
        bb = g.get_bbox_to_anchor()
        try:
            x_, y_ = fig.transFigure.inverted().transform((bb.x0, bb.y1))
            g.set_bbox_to_anchor((x_, y_ * s), transform=fig.transFigure)
        except Exception:
            pass
    fig.text(x0, 1 - 0.10 / H2, title, fontsize=TITLE_FS, ha='left', va='top', color=fs.INK)
    if lg is not None:
        lg.set_bbox_to_anchor((x0 - 0.004, 1 - 0.28 / H2), transform=fig.transFigure)
    return lg


def panel(ax, letter, title, fontsize=8):
    """Panel title starting just right of the y axis; the letter is placed at save time,
    level with the left edge of the tick labels."""
    ax.set_title(title, fontsize=fontsize, loc='left', pad=4, color=fs.INK)
    ax.figure.__dict__.setdefault('_panels', []).append((ax, letter))


def _place_letters(fig):
    pl = fig.__dict__.get('_panels')
    if not pl:
        return
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    W = fig.get_size_inches()[0]
    for ax, letter in pl:
        bb_ax = ax.get_window_extent(r)
        ttl = ax._left_title
        ttl.set_x(0.07 / max(bb_ax.width / fig.dpi, 0.3))      # 0.07 in right of the axis
        labs = [t for t in ax.get_yticklabels() if t.get_visible() and t.get_text().strip()
                and bb_ax.y0 - 2 <= t.get_window_extent(r).y0 <= bb_ax.y1 + 2]
        if labs and ax.yaxis.get_visible():
            xl = min(t.get_window_extent(r).x0 for t in labs)
        else:
            xl = bb_ax.x0 - 0.10 * fig.dpi
        tb = ttl.get_window_extent(r)
        if tb.x1 > fig.bbox.x1 - 4 and '\n' not in ttl.get_text():
            # too long for the page: break at the space nearest the middle
            t_ = ttl.get_text(); sp = [i for i, ch in enumerate(t_) if ch == ' ']
            if sp:
                k = min(sp, key=lambda i: abs(i - len(t_) / 2))
                ttl.set_text(t_[:k] + '\n' + t_[k + 1:]); ttl.set_linespacing(1.25)
                fig.canvas.draw(); tb = ttl.get_window_extent(r)
        # level with the panel title, but never low enough to touch the top tick label
        x_, y_ = inv.transform((xl, max(tb.y0, bb_ax.y1 + 0.07 * fig.dpi)))
        fig.text(max(x_, 0.004), y_, letter, fontsize=9, fontweight='bold', color=fs.INK,
                 ha='left', va='bottom')


# ------------------------------------------- per-residue interaction-type profiles
# The footprint says how much surface a residue buries; it says nothing about HOW that
# surface is held. These counts answer the second question on the same residue axis:
# how many salt bridges, hydrogen bonds, stacking and cation-pi contacts each residue
# makes across the interfaces of its environment, averaged over the symmetry copies -
# and how many partner residues it packs against through apolar (C/S-C/S) contacts.
# A hydrophobic contact is counted once per partner residue with at least --phobic-min
# apolar atom contacts, the same rule as the hydrophobic edges of the network figure, so
# the track counts residue-residue contacts on one scale with the bonds.
INTORD = ['salt', 'hbond', 'stack', 'catpi', 'phob']
KINDMAP = {'saltbridge': 'salt', 'hbond': 'hbond', 'pi_stack_T': 'stack',
           'pi_stack_parallel': 'stack', 'cation_pi': 'catpi'}
INTRES = collections.defaultdict(collections.Counter)
for _df in (B, AR):
    if _df is None or not len(_df):
        continue
    for _c1, _r1, _c2, _r2, _k in zip(_df.c1, _df.ri1, _df.c2, _df.ri2, _df.kind):
        _kk = KINDMAP.get(str(_k))
        if _kk is None:
            continue
        INTRES[(_c1, int(_r1))][_kk] += 1
        INTRES[(_c2, int(_r2))][_kk] += 1
try:
    _PH = pd.read_csv('interface_hydrophobic.csv')
    _PH = _PH[_PH.n_contacts >= args.phobic_min]
    for _c1, _r1, _c2, _r2 in zip(_PH.c1, _PH.ri1, _PH.c2, _PH.ri2):
        INTRES[(_c1, int(_r1))]['phob'] += 1
        INTRES[(_c2, int(_r2))]['phob'] += 1
except Exception:                      # no table, or an empty one: no hydrophobic counts
    pass

# Residues lining a bound ligand. A ligand belongs to its chain in the surface calculation, so
# the area it buries never shows as interface burial: take it from ligand_residues.csv, per
# ligand code, with the contacts made with it (metal coordination, salt bridge, H-bond, and a
# hydrophobic contact for >= --ligand-phobic-min apolar atom pairs, default 1). Used by the
# 3D renders and the ChimeraX scripts, so pocket residues are coloured too.
LIGBY = collections.defaultdict(lambda: collections.defaultdict(float))
LIGINT = collections.defaultdict(collections.Counter)
if LIGRES is not None and len(LIGRES):
    for _r in LIGRES.itertuples():
        _k = (str(_r.chain), int(_r.resi))
        LIGBY[_k][_r.lig_resn] += float(_r.dsasa)
        for _kind, _n in (('metal', _r.n_coord), ('salt', _r.n_saltbridge),
                          ('hbond', _r.n_hbond)):
            if _n:
                LIGINT[_k][_kind] += int(_n)
        if _r.n_apolar >= args.ligand_phobic_min:
            LIGINT[_k]['phob'] += 1


def int_counts(key):
    # contacts of a residue with other chains AND with bound ligands
    a, b = INTRES.get(key), LIGINT.get(key)
    if not b:
        return a
    c = collections.Counter(a or {}); c.update(b)
    return c


def lig_buried(key):
    # area a residue loses to bound ligands, by ligand code ({} when it lines none)
    return dict(LIGBY[key]) if key in LIGBY else {}


def lig_tint(code):
    # pocket residues: the ligand's colour lightened, so the ligand itself stays distinct
    return mpl.colors.to_hex(0.6 * np.array(mpl.colors.to_rgb(lig_colour(code))) + 0.4)
HAS_INT = bool(INTRES) and not args.no_interaction_track


def interaction_profile(env, lo, hi):
    """Mean count of each interaction type per residue, per monomer of this environment."""
    chs = [c for c in env_of if env_of[c] == env]
    n = max(1, len(chs))
    out = {k: np.zeros(hi - lo + 1) for k in INTORD}
    for c in chs:
        for ri in range(lo, hi + 1):
            cnt = INTRES.get((c, ri))
            if cnt:
                for k, v in cnt.items():
                    out[k][ri - lo] += v / n
    return out



# ============================================================ footprints
with RPT.guard('footprint figures', ok_detail='fig1..N_<protein>_footprints'):
    def footprint_fig(ent, fname, ph=1.15, dh=0.42, chh=0.13, ih=0.52, sh=0.13):
        """One figure per protein: buried area per residue, per symmetry-independent environment.

    Long chains are wrapped onto several lines, because a 1,000-residue protein squeezed
    onto one axis hides exactly the per-residue detail the figure exists to show. The
    number of lines is chosen so they come out near-equal rather than leaving a nearly
    empty last line, and every line spans the same number of residues so bar widths stay
    comparable down the whole figure.

    Axes are placed in inches rather than by gridspec, so the spacing is the same whether
    the protein needs one line or six.
    """
        sub_all = ENV[ENV.entity_name == ent]
        envs = sorted(sub_all.env.unique())
        parts = [k for k in sub_all[PARTKEY].unique()]
        parts = ([c for c in CATS if c in parts] if HOMO else
                 [x for x in ENVORD if x in parts] if SUB_FOOT else
                 [e for e in ENTS if e in parts])
        lo, hi = int(sub_all.resi.min()), int(sub_all.resi.max())
        span = hi - lo + 1
        nseg = max(1, int(round(span / PERLINE)))
        seglen = int(np.ceil(span / nseg))
        segs = [(lo + i * seglen, lo + (i + 1) * seglen - 1) for i in range(nseg)]
        cons = CONS.get(ent)
        solv = SOLV.get(ent) if args.solvation_track else None
        pivs = {}
        for e in envs:
            sdf = sub_all[sub_all.env == e]
            P = sdf.pivot_table(index='resi', columns=PARTKEY, values='dsasa',
                                aggfunc='sum').reindex(range(lo, hi + 1)).fillna(0)
            for k in parts:
                if k not in P:
                    P[k] = 0.0
            pivs[e] = P[parts]
        # surface each residue loses to a bound ligand (its pocket), averaged over the copies
        # of the environment and drawn on top of the protein partners; the totals, labels and
        # density stay protein-only
        ligp = {}
        if LIGRES is not None:
            for e in envs:
                chs = [c for c in env_of if env_of[c] == e and prot.get(c) == ent]
                sub = LIGRES[LIGRES.chain.isin(chs)]
                if len(sub):
                    ligp[e] = (sub.pivot_table(index='resi', columns='lig_resn', values='dsasa',
                                               aggfunc='sum').reindex(range(lo, hi + 1))
                               .fillna(0) / max(len(chs), 1))
        ligkeys = sorted({k for p in ligp.values() for k in p.columns})
        ymax = max(25.0, np.ceil(max((p.sum(axis=1) + (ligp[e].sum(axis=1) if e in ligp else 0)).max()
                                     for e, p in pivs.items()) / 25) * 25)
        dmax = max(gaussian_filter1d(p.sum(axis=1).to_numpy(), 3).max() for p in pivs.values())
        iprof = {e: interaction_profile(e, lo, hi) for e in envs} if HAS_INT else {}
        slim = max(1e-9, float(np.percentile(np.abs(list(solv.values())), 97))) if solv else 1.0
        imax = float(np.ceil(max([np.sum(list(p.values()), axis=0).max()
                                  for p in iprof.values()] + [1.0])))

        # All three y-labels are pinned to one x in axes coordinates, to the LEFT of every
        # tick label. Letting matplotlib place them puts each one just outside its own tick
        # labels, which on the short conservation strip lands it on top of the density
        # axis's "0" tick.
        YLAB_X = -0.058
        # The legend is grouped into columns, one group per column, so its height is set by
        # the LONGEST group. Reserve the top margin from that count rather than a constant,
        # or the bottom row of the legend lands on the first panel's title.
        n_int_kinds = sum(1 for k in INTORD
                          if HAS_INT and any(iprof[e][k].sum() > 0 for e in envs)) if HAS_INT else 0
        leg_rows = max(1 + len(parts) + len(ligkeys), (1 + n_int_kinds) if HAS_INT else 0, 4,
                       3 if solv else 0, 3 if cons else 0)
        TOP = 0.34 + 0.108 * leg_rows               # inches: figure title + grouped legend
        if solv and cons:                           # two stacked colour bars at the right
            TOP = max(TOP, 0.34 + 0.62 + 0.36 + 0.10)
        BOT = 0.40
        GAP_AX, GAP_SEG, GAP_ENV, TITLE_H = 0.05, 0.30, 0.34, 0.20
        # a wider gap before the conservation strip: its label and the density label are
        # both rotated and sit in the same column, so too little space makes the two read
        # as one phrase
        GAP_CONS = 0.17
        ints = HAS_INT
        seg_h = (ph + GAP_AX + dh + ((GAP_AX + ih) if ints else 0)
                 + ((GAP_CONS + sh) if solv else 0) + ((GAP_CONS + chh) if cons else 0))
        env_h = TITLE_H + nseg * seg_h + (nseg - 1) * GAP_SEG
        H = TOP + len(envs) * env_h + (len(envs) - 1) * GAP_ENV + BOT
        W = 7.2
        L, Wd = 0.085, 0.900
        fig = plt.figure(figsize=(W, H))

        def axes_at(y_top_in, h_in):
            return fig.add_axes([L, (H - y_top_in - h_in) / H, Wd, h_in / H])

        y = TOP
        for k, e in enumerate(envs):
            P = pivs[e]; tot = P.sum(axis=1)
            nco = sum(1 for c in env_of if env_of[c] == e)
            # residues this environment's chains actually contain: a molecule modelled in
            # pieces (two halves of one DNA) shares the axis, but each piece draws its
            # density, ΔG and conservation only where it has residues
            _have = {r.id[1] for c in env_of if env_of[c] == e and prot.get(c) == ent
                     for r in model[c] if r.id[0] == ' '}
            _hlo, _hhi = (min(_have), max(_have)) if _have else (lo, hi)
            fig.text(L, (H - y - 0.06) / H,
                     f'environment {env_tag(e)}  ({nco} {"copy" if nco == 1 else "copies"})   ·   '
                     f'{tot.sum():.0f} Å$^2$ buried per monomer',
                     fontsize=7.5, ha='left', va='top', color=fs.INK)
            y += TITLE_H
            for si, (s0, s1) in enumerate(segs):
                ax = axes_at(y, ph)
                x0, x1 = s0 - 4, s0 + seglen + 3
                ax.set_xlim(x0, x1); ax.set_ylim(-0.19 * ymax, ymax * 1.32); fig.canvas.draw()
                bot = np.zeros(len(P))
                for kk in parts:
                    v = P[kk].to_numpy()
                    if v.sum() > 0:
                        fs.sbar(ax, P.index.to_numpy(), v, bottoms=bot, width=1.0,
                                color=PARTCOL.get(kk, '#999999'), round_pt=1.0, gap_pt=0.35)
                    bot = bot + v
                for kk in ligkeys:
                    if e in ligp and kk in ligp[e]:
                        v = ligp[e][kk].reindex(P.index).fillna(0).to_numpy()
                        if v.sum() > 0:
                            fs.sbar(ax, P.index.to_numpy(), v, bottoms=bot, width=1.0,
                                    color=lig_colour(kk), round_pt=1.0, gap_pt=0.35)
                        bot = bot + v
                ch = e[0]
                ri = np.array([r for r in P.index if s0 <= r <= s1 and (ch, r) in SSc.index]) \
                    if len(SSc) else np.array([])
                if len(ri) > 3:
                    fs.ss_ribbon(ax, ri, [SSc[(ch, r)] for r in ri], -0.155 * ymax, 0.095 * ymax)
                minsep = max(1.0, (x1 - x0) / 26.0)
                seg_tot = tot[(tot.index >= s0) & (tot.index <= s1)]
                sel = []
                for r in seg_tot.sort_values(ascending=False).index:
                    if seg_tot[r] <= 0:
                        break
                    if all(abs(r - t) > minsep for t in sel):
                        sel.append(r)
                    if len(sel) == 6:
                        break
                for r in sel:
                    ax.plot([r, r], [tot[r] + ymax * 0.02, ymax * 1.0], lw=0.45, color='0.68', zorder=1)
                    rn = sub_all[sub_all.resi == r].resn.iloc[0]
                    ax.text(r, ymax * 1.02, f'{ONE.get(rn, rn)}{r}', rotation=90, ha='center',
                            va='bottom', fontsize=6, color=fs.INK)
                ax.set_yticks(np.arange(0, ymax + 1, 50 if ymax > 120 else 25))
                tidy(ax); ax.spines['bottom'].set_visible(False)
                ax.tick_params(labelbottom=False, bottom=False)
                ax.set_ylabel('buried Å$^2$', fontsize=7)
                ax.yaxis.set_label_coords(YLAB_X, 0.5)
                y += ph + GAP_AX

                if ints:
                    axi = axes_at(y, ih)
                    axi.set_xlim(x0, x1); axi.set_ylim(0, imax * 1.15); fig.canvas.draw()
                    xs = np.arange(lo, hi + 1)
                    m = (xs >= s0) & (xs <= s1)
                    bot = np.zeros(m.sum())
                    for k in INTORD:
                        v = iprof[e][k][m]
                        if v.sum() > 0:
                            fs.sbar(axi, xs[m], v, bottoms=bot, width=1.0,
                                    color=fs.INTCOL[k], round_pt=1.0, gap_pt=0.35)
                        bot = bot + v
                    if imax <= 3:
                        axi.set_yticks(np.arange(0, imax + 0.1, 1))
                    else:                        # a short track: 0, middle, top at most
                        _top = int(np.floor(imax))
                        axi.set_yticks([0, _top] if _top < 6 else [0, _top // 2, _top])
                    tidy(axi); axi.spines['bottom'].set_visible(False)
                    axi.tick_params(labelbottom=False, bottom=False, labelsize=5.5)
                    axi.set_ylabel('contacts', fontsize=6.5)
                    axi.yaxis.set_label_coords(YLAB_X, 0.5)
                    y += ih + GAP_AX

                axd = axes_at(y, dh)
                pad = 15                             # smooth with a margin, then crop
                w = P.index[(P.index >= max(s0 - pad, _hlo)) & (P.index <= min(s1 + pad, _hhi))]
                axd.set_xlim(x0, x1); fig.canvas.draw()
                fs.density_plot(axd, w.to_numpy(), tot.reindex(w).fillna(0).to_numpy(),
                                DARK[ent], vmax=dmax)
                axd.set_xlim(x0, x1)
                axd.set_yticks([0, np.floor(dmax / 10) * 10]); tidy(axd)
                axd.tick_params(labelsize=5.5); axd.set_ylabel('density', fontsize=6.5)
                axd.yaxis.set_label_coords(YLAB_X, 0.5)
                last = axd
                y += dh
                if solv:
                    y += GAP_CONS
                    axs_ = axes_at(y, sh)
                    xs2 = np.array([r for r in range(s0, s1 + 1) if r in solv and r in _have])
                    if len(xs2):
                        vals = np.array([solv[r] for r in xs2])
                        lim = max(1e-9, np.percentile(np.abs(list(solv.values())), 97))
                        axs_.bar(xs2, np.ones(len(xs2)), width=1.0, align='center',
                                 color=fs.solv_cmap()((np.clip(vals, -lim, lim) / lim + 1) / 2),
                                 edgecolor='none', zorder=2)
                    axs_.set_xlim(x0, x1); axs_.set_ylim(0, 1); axs_.set_yticks([])
                    axs_.set_ylabel('ΔG', fontsize=6.5)
                    axs_.yaxis.set_label_coords(YLAB_X, 0.45)
                    for sp in ('top', 'right', 'left'):
                        axs_.spines[sp].set_visible(False)
                    axs_.spines['bottom'].set_color('#AAAAAA')
                    axs_.tick_params(colors='#666666', labelsize=5.5)
                    axd.tick_params(labelbottom=False, bottom=False)
                    axd.spines['bottom'].set_visible(False)
                    last = axs_
                    y += sh
                if cons:
                    y += GAP_CONS
                    axc = axes_at(y, chh)
                    seg_r = [r for r in range(s0, s1 + 1) if r in cons and r in _have]
                    if seg_r:
                        axc.bar(seg_r, [1] * len(seg_r), width=1.0, align='center',
                                color=[fs.CONSURF[cons[r] - 1] for r in seg_r],
                                edgecolor='none', zorder=2)
                    axc.set_xlim(x0, x1); axc.set_ylim(0, 1); axc.set_yticks([])
                    axc.set_ylabel('cons.', fontsize=6.5)
                    axc.yaxis.set_label_coords(YLAB_X, 0.45)
                    for sp in ('top', 'right', 'left'):
                        axc.spines[sp].set_visible(False)
                    axc.spines['bottom'].set_color('#AAAAAA')
                    axc.tick_params(colors='#666666', labelsize=5.5)
                    last.tick_params(labelbottom=False, bottom=False)
                    last.spines['bottom'].set_visible(False)
                    last = axc
                    y += chh
                if si == nseg - 1 and k == len(envs) - 1:
                    last.set_xlabel('residue number')
                y += GAP_SEG if si < nseg - 1 else 0
            y += GAP_ENV
        lab = 'buried at' if HOMO else 'buried by'
        BLANK = mpl.patches.Patch(fc='none', ec='none', label=' ')

        def title(t):
            return mpl.patches.Patch(fc='none', ec='none',
                                     label=r'$\bf{' + t.replace(' ', r'\ ') + '}$')

        groups = [[title(lab)] + [mpl.patches.Patch(fc=PARTCOL.get(k, '#999999'), ec='none',
                                                    label=PARTLAB.get(k, str(k))) for k in parts]
                  + [mpl.patches.Patch(fc=lig_colour(k), ec='none', label=f'{lig_label(k)} (ligand)')
                     for k in ligkeys]]
        if HAS_INT:
            g = [title('interaction')]
            g += [mpl.patches.Patch(fc=fs.INTCOL[k], ec='none', label=t)
                  for k, t in [('salt', 'salt bridge'), ('hbond', 'hydrogen bond'),
                               ('stack', 'aromatic stacking'), ('catpi', 'cation–π'),
                               ('phob', 'hydrophobic contact')]
                  if any(iprof[e][k].sum() > 0 for e in envs)]
            groups.append(g)
        groups.append([title('structure'),
                       mpl.patches.Patch(fc='#6E7B8B', ec='none', label='α-helix'),
                       mpl.patches.Patch(fc='#AFB7C0', ec='none', label='β-strand'),
                       mpl.patches.Patch(fc=DARK[ent], ec='none', label='interaction density')])
        rows = max(len(g) for g in groups)
        h = [x for g in groups for x in (g + [BLANK] * (rows - len(g)))]
        _ttl = fig.text(L, 1 - 0.13 / H, f'Interface footprint per symmetry-independent '
                        f'environment — {ent}', fontsize=8.5, ha='left', va='top', color=fs.INK)
        if solv or cons:
            # shrink (down to 6.5 pt) so the title stops short of the colour bars
            _lim = (0.985 - 1.35 / 7.2 - 0.015) * fig.get_size_inches()[0] * fig.dpi
            fig.canvas.draw()
            _x1 = _ttl.get_window_extent().x1
            _x0 = _ttl.get_window_extent().x0
            if _x1 > _lim:
                _ttl.set_fontsize(max(6.5, 8.5 * (_lim - _x0) / (_x1 - _x0)))
                fig.canvas.draw()
                if _ttl.get_window_extent().x1 > _lim:
                    _ttl.set_text(f'Interface footprint per symmetry-independent environment\n— {ent}')
        _flg = fig.legend(handles=h, frameon=False, fontsize=6.2, loc='upper left',
                          ncol=len(groups), bbox_to_anchor=(L, 1 - 0.26 / H),
                          handlelength=1.0, columnspacing=1.6, handletextpad=0.4,
                          labelspacing=0.30)
        align_group_titles(_flg)
        # continuous and graded quantities get a scale, not two swatches; the conservation
        # bar sits under the ΔG bar (or in its place when the ΔG strip is off)
        cb_w, cb_h, cb_top = 1.35, 0.085, 0.34
        x0f = 0.985 - cb_w / 7.2
        if cons:
            ct = cb_top + (0.62 if solv else 0.0)
            axcc = fig.add_axes([x0f, (H - ct - cb_h) / H, cb_w / 7.2, cb_h / H])
            mpc = mpl.cm.ScalarMappable(norm=mpl.colors.BoundaryNorm(np.arange(0.5, 10.5), 9),
                                        cmap=mpl.colors.ListedColormap(fs.CONSURF))
            cbc = fig.colorbar(mpc, cax=axcc, orientation='horizontal')
            cbc.set_ticks([1, 5, 9])
            cbc.ax.tick_params(labelsize=5.5, colors='#666666', length=2, pad=1.5)
            cbc.outline.set_visible(False)
            fig.text(x0f, (H - ct + 0.05) / H, r'$\bf{conservation}$  grade',
                     fontsize=6.2, ha='left', va='bottom', color=fs.INK)
            _dk = lambda c_: tuple(0.75 * np.array(mpl.colors.to_rgb(c_)))   # readable text
            fig.text(x0f, (H - ct - cb_h - 0.17) / H, 'variable', fontsize=5.6,
                     ha='left', va='top', color=_dk(fs.CONSURF[0]))
            fig.text(0.985, (H - ct - cb_h - 0.17) / H, 'conserved', fontsize=5.6,
                     ha='right', va='top', color=_dk(fs.CONSURF[-1]))
        if solv:
            axcb = fig.add_axes([x0f, (H - cb_top - cb_h) / H, cb_w / 7.2, cb_h / H])
            mp = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-slim, slim), cmap=fs.solv_cmap())
            cb = fig.colorbar(mp, cax=axcb, orientation='horizontal')
            cb.set_ticks([-slim, 0, slim])
            cb.set_ticklabels([f'{-slim:.0f}', '0', f'+{slim:.0f}'])
            cb.ax.tick_params(labelsize=5.5, colors='#666666', length=2, pad=1.5)
            cb.outline.set_visible(False)
            fig.text(x0f, (H - cb_top + 0.05) / H, r'$\bf{burial\ \Delta G}$  kcal/mol',
                     fontsize=6.2, ha='left', va='bottom', color=fs.INK)
            fig.text(x0f, (H - cb_top - cb_h - 0.17) / H, 'pays', fontsize=5.6,
                     ha='left', va='top', color=fs.SOLV_GOOD)
            fig.text(0.985, (H - cb_top - cb_h - 0.17) / H, 'costs', fontsize=5.6,
                     ha='right', va='top', color=fs.SOLV_BAD)
        save(fig, fname)


    for i, e in enumerate(ENTS, start=1):
        if len(ENV[ENV.entity_name == e]):
            footprint_fig(e, f'fig{i}_{e}_footprints')

# ============================================================ ligand pockets
with RPT.guard('fig_ligands', ok_detail='written'):
    # The contact analysis is between chains, so a cofactor bound inside one chain (haem in
    # a globin) never appears in it. This figure is the ligand's own view: every residue it
    # buries, averaged over the copies of its site, with metal coordination and polar contacts.
    if LIGRES is None or not len(LIGRES):
        RPT.skip('fig_ligands', 'no ligand in the model')
        raise runlog.Skip()
    # Bars are coloured by the strongest contact the residue makes with the ligand (in at
    # least one copy of the site); the residue's identity is in its tick label.
    _LKC = [('metal', 'metal bond (≤ 2.8 Å)', fs.INK),
            ('salt', 'salt bridge (charged N–anionic O < 4 Å)', fs.INTCOL['salt']),
            ('polar', 'hydrogen bond (N/O–N/O ≤ 3.5 Å)', fs.INTCOL['hbond']),
            ('apolar', 'apolar contact (C/S–C/S ≤ 4 Å)', fs.INTCOL['phob']),
            ('close', 'other atom contact ≤ 4 Å (polar–apolar)', '#B5B5B5'),
            ('buried', 'surface buried, no atom within 4 Å', '#E1E1E1')]
    _LKCOL = {k: c for k, _l, c in _LKC}

    def _lig_kind(r):
        if r.co > 0:
            return 'metal'
        if r.sb > 0:
            return 'salt'
        if r.hb > 0:
            return 'polar'
        if r.ap > 0:
            return 'apolar'
        return 'close' if r.dmin <= 4.0 else 'buried'

    LR = LIGRES.copy()
    if 'n_saltbridge' not in LR.columns:          # tables from before salt bridges were typed
        LR['n_saltbridge'] = 0
    LR['host_env'] = LR.lig_chain.map(env_of)
    LR['res_env'] = LR.chain.map(env_of)
    LR = LR.dropna(subset=['host_env', 'res_env'])
    PANELS = []
    for (code, henv), g in LR.groupby(['lig_resn', 'host_env'], sort=False):
        ncp = g[['lig_chain', 'lig_resi']].drop_duplicates().shape[0]
        g = g.assign(own=(g.own_chain.astype(bool) if 'own_chain' in g.columns
                          else g.chain == g.lig_chain))      # same chain, not same environment
        agg = (g.groupby(['own', 'res_env', 'resi', 'resn'])
                .agg(dsasa=('dsasa', 'sum'), hb=('n_hbond', 'sum'), co=('n_coord', 'sum'),
                     sb=('n_saltbridge', 'sum'),
                     ap=('n_apolar', 'sum'), dmin=('min_dist', 'min'),
                     chain=('chain', 'first')).reset_index())
        for k_ in ('dsasa', 'hb', 'co', 'ap', 'sb'):
            agg[k_] = agg[k_] / ncp
        agg = agg[(agg.dsasa >= 1.0) | (agg.hb > 0) | (agg.co > 0) | (agg.sb > 0)]
        agg = agg.sort_values(['own', 'res_env', 'resi'], ascending=[False, True, True])
        pk = (LIGPOC[(LIGPOC.resn == code) & (LIGPOC.chain.map(env_of) == henv)]
              if LIGPOC is not None else None)
        PANELS.append((code, henv, ncp, agg.reset_index(drop=True), pk))
    _ph = 1.05
    _FHL = 1.17 + len(PANELS) * (_ph + 0.80)
    fig = plt.figure(figsize=(7.2, _FHL))
    gs = fig.add_gridspec(len(PANELS), 1, left=0.085, right=0.985, top=1 - 0.30 / _FHL,
                          bottom=0.84 / _FHL, hspace=0.80 / _ph)
    ymax = max(max(float(a.dsasa.max()) for _, _, _, a, _ in PANELS) * 1.30, 10.0)
    used_cls = set()
    for i, (code, henv, ncp, agg, pk) in enumerate(PANELS):
        ax = fig.add_subplot(gs[i, 0])
        x = np.arange(len(agg))
        ax.set_xlim(-0.8, max(len(agg), 8) - 0.2); ax.set_ylim(0, ymax); fig.canvas.draw()
        for xi, r in zip(x, agg.itertuples()):
            kd = _lig_kind(r); used_cls.add(kd)
            if r.dsasa > 0:
                fs.sbar(ax, [xi], [r.dsasa], width=0.78, color=_LKCOL[kd], round_pt=1.2)
            _nk = {'metal': r.co, 'salt': r.sb, 'polar': r.hb}.get(kd, 0)
            if _nk >= 1.5:
                ax.text(xi, r.dsasa + ymax * 0.025, f'{_nk:.0f}', fontsize=4.8,
                        ha='center', va='bottom', color=_LKCOL[kd])
        ax.set_xticks(x)
        _one = [ONE.get(r.resn, r.resn[:1]).strip() for r in agg.itertuples()]
        ax.set_xticklabels([f'{o_}{" " if len(o_) > 1 else ""}{r.resi}{"" if r.own else "′"}'
                            for o_, r in zip(_one, agg.itertuples())],
                           rotation=90, fontsize=5.4)
        for lbl, r in zip(ax.get_xticklabels(), agg.itertuples()):
            lbl.set_color(DARK.get(prot.get(r.chain), '#555555'))
            if not r.own:
                lbl.set_fontstyle('italic')
        ax.set_ylabel(f'buried by\n{lig_label(code)} (Å$^2$)', fontsize=6.6)
        ax.tick_params(axis='x', length=1.5, pad=1.5)
        ttl = f'{lig_label(code)} in {ENVLAB.get(henv, henv)}  ({ncp} {"copy" if ncp == 1 else "copies"})'
        if pk is not None and len(pk):
            ttl += (f'  ·  {100 * pk.ligand_buried_frac.mean():.0f} % of the ligand buried'
                    f'  ·  {pk.protein_area_buried.mean():.0f} Å$^2$ of protein'
                    f'  ·  {pk.n_coord.mean():.0f} metal bond{"s" if round(pk.n_coord.mean()) != 1 else ""}')
            _nsb = pk.n_saltbridge.mean() if 'n_saltbridge' in pk.columns else 0.0
            if _nsb >= 0.5:
                ttl += f'  ·  {_nsb:.0f} salt bridge{"s" if round(_nsb) != 1 else ""}'
            ttl += f'  ·  {pk.n_hbond.mean():.0f} H-bond{"s" if round(pk.n_hbond.mean()) != 1 else ""}'
        panel(ax, chr(ord('a') + i), ttl, fontsize=7.2)
        tidy(ax)
        if (~agg.own).any():
            ax.axvline(int((agg.own).sum()) - 0.5, color='#CCCCCC', lw=0.6, ls=(0, (3, 2)))
    hc = [mpl.patches.Patch(fc=c, ec='none', label=l) for k, l, c in _LKC if k in used_cls]
    fig.text(0.085, 0.012, 'Bars: surface each residue loses to the ligand, mean over the copies of '
             'the site, coloured by the strongest contact it makes in any copy\n(metal > salt bridge > '
             'H-bond > apolar > other); numbers: count of such bonds when more than one. Residues '
             'of the host chain first; after the dashed line,\nresidues of other chains (italic, primed). '
             'Per-residue counts of every contact type are in ligand_residues.csv.',
             fontsize=5.2, color='#8A8A8A', ha='left', va='bottom', linespacing=1.4)
    add_header(fig, 'Ligand pockets', [('strongest contact with the ligand', hc)], maxrows=3)
    save(fig, 'fig_ligands')

# ============================================================ architecture
with RPT.guard('fig_architecture', ok_detail='written'):
    fig = plt.figure(figsize=(7.2, 4.0))
    gs = fig.add_gridspec(1, 1, left=0.085, right=0.76, top=0.92, bottom=0.13)
    ax = fig.add_subplot(gs[0, 0])
    envs_all = sorted(set(env_of.values()))
    for _, r in S.iterrows():
        t1, z1 = GEO.loc[r.c1, 'theta'], GEO.loc[r.c1, 'z']
        t2, z2 = GEO.loc[r.c2, 'theta'], GEO.loc[r.c2, 'z']
        lw = 0.22 + 3.0 * r.area / max(1.0, S.area.max())
        if abs(t1 - t2) > 180:
            s = 360 if t2 < t1 else -360
            ax.plot([t1, t2 + s], [z1, z2], lw=lw, color='#C9CDD2', zorder=1, solid_capstyle='round')
            ax.plot([t1 - s, t2], [z1, z2], lw=lw, color='#C9CDD2', zorder=1, solid_capstyle='round')
        else:
            ax.plot([t1, t2], [z1, z2], lw=lw, color='#C9CDD2', zorder=1, solid_capstyle='round')
    for c in GEO.index:
        col = CHAINCOL.get(c, ENVCOL[env_of[c]])
        ax.scatter(GEO.loc[c, 'theta'], GEO.loc[c, 'z'], s=120, color=col,
                   edgecolor='white', lw=0.9, zorder=3)
        dark = sum(int(col[i:i + 2], 16) for i in (1, 3, 5)) / 3 < 150
        ax.text(GEO.loc[c, 'theta'], GEO.loc[c, 'z'], c, ha='center', va='center',
                fontsize=5.4, color='white' if dark else '#333333', zorder=4, fontweight='bold')
    # bound ligands: a diamond at the ligand's own position in the symmetry frame, in its
    # colour, joined by a thin dashed line to every chain it touches (ligand_residues.csv)
    _ligcodes = []
    try:
        _R = np.asarray(CFG['frame_rotation'], float); _O = np.asarray(CFG['frame_origin'], float)
    except Exception:
        _R, _O = None, None
    _touch = collections.defaultdict(set)
    if LIGRES is not None and len(LIGRES):
        for _r in LIGRES.itertuples():
            # a line only to chains in atom contact (<= 4 A); second-shell burial of a
            # few A^2 (e.g. haem - beta Arg40 at 5.7 A in 4HHB) is not a contact
            if str(_r.chain) == str(_r.lig_chain) or float(_r.min_dist) <= 4.0:
                _touch[(str(_r.lig_chain), int(_r.lig_resi))].add(str(_r.chain))
    if _R is not None and _R.shape == (3, 3):
        for _nm, _lc, _li, _cen in LIGINST:
            d = (_cen - _O) @ _R.T
            lt, lz = float(np.degrees(np.arctan2(d[1], d[0]))), float(d[2])
            for c in sorted(_touch.get((_lc, int(_li)), {_lc})):
                if c not in GEO.index:
                    continue
                ct, cz = GEO.loc[c, 'theta'], GEO.loc[c, 'z']
                _segs = [([lt, ct], [lz, cz])]
                if abs(ct - lt) > 180:           # across +-180: draw it on both edges
                    sh = 360 if lt > ct else -360
                    _segs = [([lt, ct + sh], [lz, cz]), ([lt - sh, ct], [lz, cz])]
                for _xs, _ys in _segs:
                    ax.plot(_xs, _ys, lw=0.6, ls=(0, (2, 1.5)), color=lig_colour(_nm),
                            zorder=2, alpha=0.9)
            ax.scatter(lt, lz, s=42, marker='D', color=lig_colour(_nm), edgecolor='#1E1E1E',
                       lw=0.5, zorder=5)
            if _nm not in _ligcodes:
                _ligcodes.append(_nm)
    ax.set_xticks(np.arange(-180, 181, 60)); ax.set_xlim(-195, 195)
    _zr = float(GEO.z.max() - GEO.z.min())
    if _zr < 10.0:
        # one layer: the axial spread is rounding noise, so show ±20 Å around it and say so
        _zc = float(GEO.z.mean()); ax.set_ylim(_zc - 20, _zc + 20)
        ax.text(0.99, 0.03, f'all chains within {max(_zr, 0.1):.1f} Å along the axis (one layer)',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=5.6, color='#8A8A8A')
    ax.set_xlabel('angular position around the symmetry axis (°)')
    ax.set_ylabel('position along axis (Å)')
    ax.set_title(f'Contact topology, cylinder unrolled — point group {CFG["point_group"]}; '
                 'line width ∝ buried area', fontsize=8, loc='left', pad=4, color=fs.INK)
    tidy(ax)
    yy = 0.92
    for e in ENTS:
        if CHAIN_BUDGET:
            mine = [c for c in GEO.index if prot.get(c) == e]
            labs = [f'chain {c}' for c in mine]
            hh = [mpl.patches.Patch(fc=CHAINCOL[c], ec='white', lw=0.5, label=t)
                  for c, t in zip(mine, labs)]
        else:
            mine = [x for x in envs_all if prot[x[0]] == e]
            labs = [env_str(x, 9) for x in mine]
            hh = [mpl.patches.Patch(fc=ENVCOL[x], ec='white', lw=0.5, label=t)
                  for x, t in zip(mine, labs)]
        lg = fig.legend(handles=hh, frameon=False, fontsize=6.0, loc='upper left',
                        bbox_to_anchor=(0.775, yy), handlelength=1.1, labelspacing=0.4,
                        title=e, title_fontsize=6.6)
        lg._legend_box.align = 'left'
        yy -= 0.10 + 0.055 * sum(t.count('\n') + 1 for t in labs)
    if _ligcodes:
        hh = [mpl.lines.Line2D([], [], marker='D', ls=(0, (2, 1.5)), lw=0.6, ms=4.2,
                               color=lig_colour(n_), markeredgecolor='#1E1E1E', mew=0.5,
                               label=lig_label(n_)) for n_ in _ligcodes]
        lg = fig.legend(handles=hh, frameon=False, fontsize=6.0, loc='upper left',
                        bbox_to_anchor=(0.775, yy), handlelength=1.6, labelspacing=0.4,
                        title='ligands (line = chain within 4 Å)', title_fontsize=6.6)
        lg._legend_box.align = 'left'
        yy -= 0.10 + 0.055 * len(_ligcodes)
    # Key for the line width, drawn with the SAME mapping as the edges above, so a thickness
    # can be read back as an area instead of only being compared with its neighbours.
    _amax = max(1.0, S.area.max())
    _KW, _KH = 1.15, 0.26                                   # inches
    _axk = fig.add_axes([0.782, max(yy - 0.17, 0.08), _KW / 7.2, _KH / 4.0])
    _axk.set_xlim(0, _amax); _axk.set_ylim(-1, 1); _axk.axis('off')
    _aa = np.linspace(0, _amax, 200)
    _half = (0.22 + 3.0 * _aa / _amax) / 2.0                # points
    _pt2y = 2.0 / (_KH * 72.0)
    _axk.fill_between(_aa, -_half * _pt2y, _half * _pt2y, facecolor='#C9CDD2',
                      edgecolor='none')
    def _nice(v):                                   # two significant figures, never above v
        if v <= 0:
            return 0.0
        p = 10 ** (np.floor(np.log10(v)) - 1)
        return float(np.floor(v / p) * p)
    for _v, _ha in ((0.0, 'left'), (_nice(_amax / 2), 'center'), (_nice(_amax), 'right')):
        _axk.text(_v, -0.85, f'{_v:,.0f}', fontsize=5.0, ha=_ha, va='top',
                  color=fs.INK, alpha=0.75)
    _axk.text(0, 1.0, 'buried area (Å$^2$)', fontsize=5.8, ha='left', va='bottom',
              color=fs.INK)
    save(fig, 'fig_architecture')

# ---------------------------------------------------------------- bar geometry
# A horizontal bar must come out the same thickness whatever the model contains. With a
# fixed canvas, a run with one interface class stretched that single bar over the whole
# panel. So the plotting area is sized in INCHES from the number of rows and the figure
# grows or shrinks with it; the legend column sets a floor on the height, and the axes
# stay anchored at the top, so a short plot simply leaves space below it.
ROW_IN = 0.42                      # inches per row slot (bar plus its share of the gap)


def bar_geom(nrows, head=0.50, foot=0.52, legend_in=0.0):
    """(figure height, top, bottom) in inches / figure fractions for nrows bars."""
    axh = ROW_IN * (nrows + 0.6)
    fh = head + max(axh, legend_in) + foot
    top = 1.0 - head / fh
    return fh, top, top - axh / fh


def bar_ylim(ax, n, nmax):
    """n rows inside a box sized for nmax, hung from the top so the pitch is identical."""
    ax.set_ylim(n - 0.2 - (nmax + 0.6), n - 0.2)


def refit_bars(fig, gs, legs, nrows, head=0.50, foot=0.52, lg_x=0.815, lg_gap=0.18):
    """Resize the canvas so the bars keep ROW_IN per row AND the legend column fits.

    The legend height depends on the font, not on the figure, so it is measured once
    and is still valid after the resize. With many rows the bars set the height; with
    one or two rows the legend does, and the axes simply sit at the top of it."""
    fig.canvas.draw()
    lh = [lg.get_window_extent().height / fig.dpi for lg in legs]
    need = sum(lh) + lg_gap * max(len(lh) - 1, 0)
    axh = ROW_IN * (nrows + 0.6)
    fh = head + max(axh, need) + foot
    fig.set_size_inches(7.2, fh)
    top = 1.0 - head / fh
    gs.update(top=top, bottom=top - axh / fh)
    yy = top - 0.01
    for lg, h in zip(legs, lh):
        lg.set_bbox_to_anchor((lg_x, yy), transform=fig.transFigure)
        yy -= (h + lg_gap) / fh
    return fh


# ============================================================ inventory
with RPT.guard('fig_inventory', ok_detail='written'):
    _rows = (sorted({c for c in BUDG.chain.astype(str)}, key=lambda c: (ENTS.index(prot[c]), c))
             if CHAIN_BUDGET else
             sorted(set(BUDG.env), key=lambda e: (ENTS.index(prot[e[0]]), e)))
    _rows = _rows + [('lig', k) for k in LIGROWS]       # one row per bound ligand site, last
    _FH, _TOP, _BOT = bar_geom(len(_rows), head=0.50, foot=0.80)
    fig = plt.figure(figsize=(7.2, _FH))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.36,
                          left=0.085, right=0.965, top=_TOP, bottom=_BOT)
    ax = fig.add_subplot(gs[0, 0])
    for i, c in enumerate(CATS):
        v = ORBC[ORBC.ctg == c].area.values
        ax.scatter(np.full(len(v), i) + np.linspace(-0.14, 0.14, max(len(v), 1))[:len(v)], v,
                   s=20, color=CATCOL[c], edgecolor='white', lw=0.5, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color='#555555', lw=1.1, zorder=4)
        ax.text(i, ORBC.area.max() * 1.10, f'{len(v)}', ha='center', fontsize=5.8, color='#888888')
    ax.text(-0.85, ORBC.area.max() * 1.10, 'n =', ha='left', fontsize=5.8, color='#888888')
    ax.set_xticks(range(len(CATS)))
    ax.set_xticklabels(CATS, fontsize=6.2, rotation=36, ha='right', rotation_mode='anchor')
    ax.set_ylabel('buried area per interface (Å$^2$)')
    ax.set_ylim(0, ORBC.area.max() * 1.20); ax.set_xlim(-0.9, len(CATS) - 0.1)
    panel(ax, 'a', 'One dot = one symmetry-unique interface')
    tidy(ax)
    ax2 = fig.add_subplot(gs[0, 1])
    rows = _rows
    y = np.arange(len(rows))[::-1]
    def _lig_ink(col):
        _cc = mpl.colors.to_rgb(col)
        return '#333333' if (0.299 * _cc[0] + 0.587 * _cc[1] + 0.114 * _cc[2]) > 0.62 else '#FFFFFF'

    def _brow(e):
        if isinstance(e, tuple):
            return pd.Series(LIGROWS[e[1]])
        return BUD.loc[BROW_MEMBERS(e, 'env')].mean()
    xmax = max(_brow(e).sum() for e in rows) * 1.25
    ax2.set_xlim(0, xmax); bar_ylim(ax2, len(rows), len(rows)); fig.canvas.draw()
    for yy_, e in zip(y, rows):
        left = 0.0
        _row = _brow(e)
        _sgl = (LIGSEGS[e[1]] if isinstance(e, tuple)
                else [(p_, float(_row.get(p_, 0.0)), BCOL[p_], None) for p_ in BKEYS])
        for part, w, _col, _tag in _sgl:
            if w > 1:
                fs.sbarh(ax2, yy_, w, left=left, height=0.62, color=_col, round_pt=2.0, gap_pt=1.1)
            left += w
        ax2.text(left + xmax * 0.015, yy_, f'{left:.0f}', va='center', fontsize=6, color='#555555')
    ax2.set_yticks(y)
    ax2.set_yticklabels([LIGRLAB[e[1]] if isinstance(e, tuple)
                         else (BLAB_[e] if CHAIN_BUDGET else env_str(e, 9))
                         for e in rows], fontsize=6.2)
    for lbl, e in zip(ax2.get_yticklabels(), rows):
        lbl.set_color(lig_colour(e[1][0]) if isinstance(e, tuple)
                      else DARK[prot[e] if CHAIN_BUDGET else prot[e[0]]])
    _unit = 'chain' if CHAIN_BUDGET else 'subunit'
    ax2.set_xlabel(f'buried area per {_unit} or ligand copy (Å$^2$)' if LIGROWS
                   else f'buried area per {_unit} (Å$^2$)')
    panel(ax2, 'b', 'Interface budget per chain' if CHAIN_BUDGET
          else 'Interface budget per independent subunit')
    tidy(ax2)
    _used = [p_ for p_ in BKEYS if BUD[p_].sum() > 0]
    hh = [mpl.patches.Patch(fc=BCOL[p_], ec='none', label=f'buried by {BLAB_[p_]}') for p_ in _used]
    _lt = [s for v in LIGSEGS.values() for s in v if s[3] == 'other chain']
    if _lt:
        hh.append(mpl.patches.Patch(fc=_lt[0][2], ec='none',
                                    label='lighter: another chain of the\nsame subunit type (ligand rows)'))
    refit_bars(fig, gs, [], len(_rows), head=0.50, foot=0.80)
    _W, _H0 = fig.get_size_inches()
    _MINA = 1.6                                   # inches: minimum height of the dot plot
    _pa, _pb = ax.get_position(), ax2.get_position()
    if _pa.height * _H0 < _MINA:
        _top_in = (1 - _pa.y1) * _H0              # head, kept
        _hb_in = _pb.height * _H0                 # bar panel keeps its row pitch
        _H1 = _H0 + (_MINA - _pa.height * _H0)
        fig.set_size_inches(_W, _H1)
        _y1 = 1 - _top_in / _H1
        ax.set_position([_pa.x0, _y1 - _MINA / _H1, _pa.width, _MINA / _H1])
        ax2.set_position([_pb.x0, _y1 - _hb_in / _H1, _pb.width, _hb_in / _H1])
    add_header(fig, 'Interface inventory', [('partner', hh)])
    save(fig, 'fig_inventory')

# ============================================================ chemistry
with RPT.guard('fig_chemistry', ok_detail='written'):
    present = [c for c in CLSORD if c in COMP.columns and COMP[c].max() > 0.002]
    _HEAD = 0.62 if LOWCONF else 0.50
    _FOOT = 0.84 if 'phob' in DEN.columns else 0.52   # the footnote needs its own band
    _FH, _TOP, _BOT = bar_geom(len(CATS), head=_HEAD, foot=_FOOT)
    fig = plt.figure(figsize=(7.2, _FH))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.30,
                          left=0.165, right=0.90, top=_TOP, bottom=_BOT)
    y = np.arange(len(CATS))[::-1]
    ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(0, 1.0); bar_ylim(ax, len(CATS), len(CATS))
    fig.canvas.draw()
    for yy_, c in zip(y, CATS):
        left = 0.0
        for cl in present:
            w = float(COMP.loc[c, cl]) if c in COMP.index else 0.0
            if w > 0.002:
                fs.sbarh(ax, yy_, w, left=left, height=0.62,
                         color=fs.CLSCOL.get(cl, '#AAAAAA'), round_pt=1.6, gap_pt=1.0)
            left += w
    ax.set_yticks(y); ax.set_yticklabels(CATS, fontsize=6.4)
    ax.set_xlabel('fraction of buried interface area'); ax.set_xticks([0, .25, .5, .75, 1])
    panel(ax, 'a', 'Chemistry of the buried surface')
    tidy(ax)
    ax2 = fig.add_subplot(gs[0, 1])
    _IK = ['salt', 'hbond', 'stack', 'catpi'] + (['phob'] if 'phob' in DEN.columns else [])
    ax2.set_xlim(0, max(1e-9, float(DEN[_IK].sum(axis=1).max())) * 1.32)
    bar_ylim(ax2, len(CATS), len(CATS)); fig.canvas.draw()
    for yy_, c in zip(y, CATS):
        left = 0.0
        for k in _IK:
            w = float(DEN.loc[c, k]) if c in DEN.index else 0.0
            if w > 0.02:
                fs.sbarh(ax2, yy_, w, left=left, height=0.62, color=fs.INTCOL[k],
                         round_pt=1.6, gap_pt=1.0)
            left += w
        _ph = float(DEN.loc[c, 'phob']) if ('phob' in _IK and c in DEN.index) else 0.0
        # the label keeps bonds and apolar contacts apart: they are different kinds of count
        _lab = f'{left - _ph:.1f}' + (f' + {_ph:.1f}' if _ph > 0.05 else '')
        ax2.text(left + ax2.get_xlim()[1] * 0.012, yy_, _lab, va='center', fontsize=6,
                 color='#555555')
    ax2.set_yticks(y); ax2.set_yticklabels([])
    ax2.set_xlabel('interactions per 1000 Å$^2$ buried')
    ttl = 'Interactions' if 'phob' in _IK else 'Directional interactions'
    if LOWCONF:
        ttl += f'\n({LOWTXT})'
    panel(ax2, 'b', ttl)
    tidy(ax2)
    h1 = [mpl.patches.Patch(fc=fs.CLSCOL.get(c, '#AAAAAA'), ec='none', label=c) for c in present]
    h2 = [mpl.patches.Patch(fc=fs.INTCOL[k], ec='none',
                            label=BLAB[k] if k != 'phob' else 'hydrophobic contact')
          for k in _IK]
    _fh = refit_bars(fig, gs, [], len(CATS), head=_HEAD, foot=_FOOT)
    if 'phob' in _IK:
        # hung just under the x labels, wherever the legend column puts the axes
        fig.text(0.165, ax.get_position().y0 - 0.50 / _fh, 'b: salt bridges, hydrogen bonds, stacking and cation–π are '
                 f'counted per bond; hydrophobic contacts per residue pair with ≥ {CFG.get("phobic_min", 3)} apolar\n'
                 'atom contacts. The label gives bonds + hydrophobic pairs.', fontsize=5.2,
                 color='#888888', ha='left', va='top', linespacing=1.4)
    add_header(fig, 'Interface chemistry', [('residue class', h1), ('interaction type', h2)])
    save(fig, 'fig_chemistry')

# ============================================================ contact maps
with RPT.guard('fig_contact_maps', ok_detail='written'):
    def draw_map(ax, c1, c2, tick_every=8):
        r1, r2 = sorted(coords[c1]), sorted(coords[c2])
        P1 = np.vstack([coords[c1][i] for i in r1])
        i1 = np.concatenate([[j] * len(coords[c1][i]) for j, i in enumerate(r1)])
        P2 = np.vstack([coords[c2][i] for i in r2])
        i2 = np.concatenate([[j] * len(coords[c2][i]) for j, i in enumerate(r2)])
        D = np.full((len(r1), len(r2)), np.nan)
        for i, js in enumerate(cKDTree(P1).query_ball_tree(cKDTree(P2), 6.0)):
            if not js:
                continue
            d = np.linalg.norm(P1[i] - P2[js], axis=1); a = i1[i]
            for jj, dd in zip(np.array(js), d):
                b = i2[jj]
                if np.isnan(D[a, b]) or dd < D[a, b]:
                    D[a, b] = dd
        m1 = np.nanmin(np.where(np.isnan(D), 99, D), axis=1) < 5.0
        m2 = np.nanmin(np.where(np.isnan(D), 99, D), axis=0) < 5.0
        if m1.sum() == 0 or m2.sum() == 0:
            return None, None, None
        sub = D[np.ix_(m1, m2)]; l1 = np.array(r1)[m1]; l2 = np.array(r2)[m2]
        f1, f2 = prot[c1], prot[c2]
        # darker = closer: on a white page a pale cell reads as "almost no contact"
        _cm = mpl.colors.LinearSegmentedColormap.from_list(
            'close', [DARK[f1], fs.blend(DARK[f1], '#FFFFFF', 0.86)])
        _nm = mpl.colors.Normalize(vmin=2.5, vmax=6.0, clip=True)
        pm = ax.pcolormesh(np.arange(len(l2) + 1), np.arange(len(l1) + 1),
                           np.ma.masked_invalid(sub), cmap=_cm, norm=_nm,
                           linewidth=0, rasterized=True)

        def _ink(y_, x_):
            # white symbols on dark (close) cells, dark symbols on pale ones
            v = sub[y_, x_]
            if np.isnan(v):
                return fs.BOND
            r_, g_, b_, _a = _cm(_nm(v))
            return '#FFFFFF' if 0.299 * r_ + 0.587 * g_ + 0.114 * b_ < 0.55 else fs.BOND
        bb = ax.get_window_extent()
        cell = min(bb.width / len(l2), bb.height / len(l1)) / ax.figure.dpi * 72
        md = float(np.clip(0.34 * cell, 0.7, 2.6)); mt = float(np.clip(0.62 * cell, 1.3, 3.6))
        lw = float(np.clip(0.14 * cell, 0.35, 0.95))
        for src in ([Bk] if ARk is None else [Bk, ARk]):
            for key, flip in (((c1, c2), False), ((c2, c1), True)):
                if key not in src.index:
                    continue
                for _, row in src.loc[[key]].iterrows():
                    a, b = (row.ri2, row.ri1) if flip else (row.ri1, row.ri2)
                    if a not in l1 or b not in l2:
                        continue
                    x = np.where(l2 == b)[0][0]; y = np.where(l1 == a)[0][0]
                    _c = _ink(y, x)
                    if src is Bk and row.kind == 'saltbridge':
                        ax.add_patch(mpl.patches.Rectangle((x, y), 1, 1, fc='none', ec=fs.BOND,
                                                           lw=lw * 1.6, zorder=5, joinstyle='round'))
                        if _c != fs.BOND:            # light inner rim so it shows on dark cells
                            ax.add_patch(mpl.patches.Rectangle(
                                (x + 0.12, y + 0.12), 0.76, 0.76, fc='none', ec=_c, lw=lw * 0.8,
                                zorder=5, joinstyle='round'))
                    elif src is Bk:
                        ax.plot(x + .5, y + .5, marker='o', ms=md, color=_c, zorder=4)
                    else:
                        ax.plot(x + .5, y + .5, marker='^', ms=mt, mfc='none', mec=_c,
                                mew=0.6, zorder=5)
        s1, s2 = max(1, len(l1) // tick_every), max(1, len(l2) // tick_every)
        ax.set_yticks(np.arange(len(l1))[::s1] + .5)
        ax.set_yticklabels(l1[::s1], fontsize=5.5, color=DARK[f1])
        ax.set_xticks(np.arange(len(l2))[::s2] + .5)
        ax.set_xticklabels(l2[::s2], fontsize=5.5, rotation=90, color=DARK[f2])
        ax.tick_params(length=2, colors='#888888')
        for sp in ax.spines.values():
            sp.set_color('#CCCCCC')
        return pm, l1, l2


    tent = ' (tentative at this resolution)' if LOWCONF else ''
    MAPLEG = [mpl.patches.Patch(fc='none', ec=fs.BOND, lw=0.8, label='salt bridge (outlined cell)' + tent),
              plt.Line2D([], [], marker='o', ls='', color=fs.BOND, ms=2.2, label='hydrogen bond' + tent),
              plt.Line2D([], [], marker='^', ls='', mfc='none', mec=fs.BOND, mew=0.6, ms=3.4,
                         label='aromatic stacking / cation–π')]
    top3 = REP.sort_values('area', ascending=False).head(3)
    # every map is a square panel of the same size, whether the model has one interface or
    # three: with fewer maps the figure gets narrower instead of stretching the panels
    _nm3 = len(top3)
    _FW = {1: 3.1, 2: 5.15}.get(_nm3, 7.2)                    # inches
    _FH = 2.95 if _nm3 == 3 else 3.15
    fig, axs = plt.subplots(1, _nm3, figsize=(_FW, _FH), squeeze=False)
    axs = axs[0]
    fig.subplots_adjust(left=0.47 / _FW, right=1 - 0.47 / _FW, top=1 - 0.59 / _FH,
                        bottom=(0.885 if _nm3 == 3 else 1.05) / _FH, wspace=0.60)
    for _a in axs:
        _a.set_box_aspect(1)
    fig.text(0.47 / _FW, 1 - 0.07 / _FH, 'Contact maps', fontsize=TITLE_FS, ha='left',
             va='top', color=fs.INK)
    fig.canvas.draw()
    pm = None
    for ax, (_, r) in zip(axs, top3.iterrows()):
        pm, _, _ = draw_map(ax, r.c1, r.c2)
        ax.set_xlabel(f'residue, chain {r.c2}  ({prot[r.c2]})', color=DARK[prot[r.c2]])
        ax.set_ylabel(f'residue, chain {r.c1}  ({prot[r.c1]})', color=DARK[prot[r.c1]])
        ax.set_title(f'{r.ctg}\n{r.c1}–{r.c2}  ·  {r.area:.0f} Å$^2$', fontsize=7.4, loc='left',
                     pad=3, color=fs.INK, linespacing=1.3)
        cb = fig.colorbar(pm, ax=ax, fraction=0.045, pad=0.03)
        cb.set_ticks([3, 4, 5, 6]); cb.ax.tick_params(labelsize=5.2, length=2, colors='#888888')
        for sp in cb.ax.spines.values():
            sp.set_color('#CCCCCC')
    if pm is not None:
        cb.set_label('min. heavy-atom distance (Å)', fontsize=6)
    fig.legend(handles=MAPLEG, frameon=False, fontsize=6.0, loc='lower center',
               ncol=3 if _nm3 == 3 else 1, bbox_to_anchor=(0.5, -0.015),
               handletextpad=0.35, columnspacing=1.4)
    save(fig, 'fig_contact_maps')

# ============================================================ area partition
with RPT.guard('fig_area_partition', ok_detail='written'):
    TOT = S.area.sum()
    catsum = S.groupby('ctg').area.sum().sort_values(ascending=False)
    _STEP = 1.5 if THIN_BUDGET else 1.2         # row pitch of panel b, in panel-a rows
    _PROWS = ([c for c in BKEYS if c in BUD.index] if CHAIN_BUDGET else list(ENTS)) + \
        [('lig', k) for k in LIGROWS]                      # chains / molecules, then ligand sites
    _RB = _STEP * (len(_PROWS) - 1) + 1.55      # panel b height, in rows
    _N = max(len(catsum), _RB - 0.6)
    _FH, _TOP, _BOT = bar_geom(_N, head=0.50, foot=0.56)
    fig = plt.figure(figsize=(7.2, _FH))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.40,
                          left=0.20, right=0.94, top=_TOP, bottom=_BOT)
    ax = fig.add_subplot(gs[0, 0]); y = np.arange(len(catsum))[::-1]
    _pmax = 100 * catsum.max() / TOT
    _xmax = 100.0 if _pmax > 60 else max(46.0, _pmax * 1.55)
    ax.set_xlim(0, _xmax); bar_ylim(ax, len(catsum), _N)
    fig.canvas.draw()
    for yy_, (c, v) in zip(y, catsum.items()):
        p_ = 100 * v / TOT
        fs.sbarh(ax, yy_, p_, left=0, height=0.60, color=CATCOL[c], round_pt=2.0, gap_pt=0)
        if p_ > 0.55 * _xmax:            # no room to the right: write it inside the bar
            _cc = mpl.colors.to_rgb(CATCOL[c])
            _light = (0.299 * _cc[0] + 0.587 * _cc[1] + 0.114 * _cc[2]) > 0.62
            ax.text(p_ - 0.02 * _xmax, yy_, f'{p_:.1f}%   ({v:,.0f} Å$^2$)', ha='right',
                    va='center', fontsize=6, color='#333333' if _light else '#FFFFFF',
                    fontweight='bold')
        else:
            ax.text(p_ + 0.01 * _xmax, yy_, f'{p_:.1f}%   ({v:,.0f} Å$^2$)',
                    va='center', fontsize=6, color='#555555')
    ax.set_yticks(y); ax.set_yticklabels(catsum.index, fontsize=6.4)
    ax.set_xlabel('share of all buried surface in the model (%)')
    if _xmax == 100.0:
        ax.set_xticks([0, 25, 50, 75, 100])
    panel(ax, 'a', f'Total buried surface = {TOT:,.0f} Å$^2$')
    tidy(ax)
    ax2 = fig.add_subplot(gs[0, 1])
    # Rows sit further apart than in panel a: above each bar there is a thin bar per partner
    # molecule (its subunits combined) and then the total, and both need their own room.
    y2 = _STEP * np.arange(len(_PROWS))[::-1]
    ax2.set_xlim(0, 100); ax2.set_ylim(-0.6, _STEP * (len(_PROWS) - 1) + 0.95); fig.canvas.draw()

    def _ink(col):
        _cc = mpl.colors.to_rgb(col)
        return '#333333' if (0.299 * _cc[0] + 0.587 * _cc[1] + 0.114 * _cc[2]) > 0.62 else '#FFFFFF'

    for yy_, e in zip(y2, _PROWS):
        tot = (pd.Series(LIGROWS[e[1]]) if isinstance(e, tuple)
               else BUD.loc[BROW_MEMBERS(e, 'prot')].mean())
        pct = 100 * tot / max(tot.sum(), 1e-9)
        left, span = 0.0, {}
        _sgl = ([(k_, 100 * a_ / max(tot.sum(), 1e-9), c_, t_) for k_, a_, c_, t_ in LIGSEGS[e[1]]]
                if isinstance(e, tuple)
                else [(p_, float(pct.get(p_, 0.0)), BCOL[p_], None) for p_ in BKEYS])
        for part, w, _col, _tag in _sgl:
            if w > 0.4:
                fs.sbarh(ax2, yy_, w, left=left, height=0.60, color=_col, round_pt=2.0, gap_pt=1.1)
                if w > 5:                           # every segment above 5 %, number only
                    ax2.text(left + w / 2, yy_, f'{w:.0f}', ha='center', va='center',
                             fontsize=5.2, color=_ink(_col), fontweight='bold')
                g = KEY_ENT.get(part, part)
                a0, a1 = span.get(g, (left, left))
                span[g] = (min(a0, left), left + w)
            left += w
        if THIN_BUDGET:
            # one thin bar per partner molecule, spanning its subunits: their combined share
            for g, (a0, a1) in span.items():
                w = a1 - a0
                _gc = PAL.get(g, BCOL.get(g, '#BDBDBD'))
                fs.sbarh(ax2, yy_ + 0.44, w, left=a0, height=0.17, color=_gc,
                         round_pt=1.2, gap_pt=1.1)
                if w > 5:
                    ax2.text(a0 + w / 2, yy_ + 0.44, f'{w:.0f}', ha='center', va='center',
                             fontsize=4.6, color=_ink(_gc), fontweight='bold')
        ax2.text(50, yy_ + (0.60 if THIN_BUDGET else 0.40), f'{tot.sum():,.0f} Å$^2$ total',
                 ha='center', va='bottom', fontsize=5.8, color='#8A8A8A')
    ax2.set_yticks(y2)
    ax2.set_yticklabels([LIGRLAB[e[1]] if isinstance(e, tuple)
                         else (BLAB_[e].replace(' ', '\nchain ', 1) if CHAIN_BUDGET and ' ' in BLAB_[e]
                               else f'{BLAB_.get(e, e)}\n' + ('chain' if CHAIN_BUDGET else 'subunit'))
                         for e in _PROWS], fontsize=7)
    for lbl, e in zip(ax2.get_yticklabels(), _PROWS):
        lbl.set_color(lig_colour(e[1][0]) if isinstance(e, tuple)
                      else DARK[prot[e] if CHAIN_BUDGET else e])
    ax2.set_xlabel('share of that row’s buried surface (%)' if LIGROWS
                   else f"share of that {'chain' if CHAIN_BUDGET else 'subunit'}’s buried surface (%)"); ax2.set_xticks([0, 25, 50, 75, 100])
    panel(ax2, 'b', 'Interface budget')
    tidy(ax2)
    _used = [p_ for p_ in BKEYS if BUD[p_].sum() > 0]
    hh = [mpl.patches.Patch(fc=BCOL[p_], ec='none', label=f'with {BLAB_[p_]}') for p_ in _used]
    _lt = [s for v in LIGSEGS.values() for s in v if s[3] == 'other chain']
    if _lt:
        hh.append(mpl.patches.Patch(fc=_lt[0][2], ec='none',
                                    label='lighter: another chain of the\nsame subunit type (ligand rows)'))
    if THIN_BUDGET:
        hh.append(mpl.patches.Patch(fc='#BDBDBD', ec='none',
                                    label=('thin bar: chains' if CHAIN_BUDGET else 'thin bar: subunits')
                                    + '\nof one molecule together'))
    refit_bars(fig, gs, [], _N, head=0.50, foot=0.56)
    # The two panels count different things - interface categories on the left, entities on
    # the right - so they get their OWN axes heights at the shared row pitch, hung from the
    # same top line. Stretching the short one to match the tall one leaves a block of empty
    # axis under three bars.
    _pos = ax2.get_position()
    _h2 = ROW_IN * _RB / fig.get_size_inches()[1]
    ax2.set_position([_pos.x0, _pos.y1 - _h2, _pos.width, _h2])
    add_header(fig, 'Buried-area partition', [('partner', hh)])
    save(fig, 'fig_area_partition')


# ============================================================ packing quality
with RPT.guard('fig_packing', ok_detail='written'):
    # Buried area says how MUCH surface is hidden; Sc says how WELL the two surfaces fit.
    # A large interface with a low Sc is a loose contact, which is a different structural
    # claim from a small, tightly interdigitated one.
    #
    # Classes, calibrated with THIS code (same radii, heavy atoms, 0.5 A grid) on crystal
    # structures of known biology (benchmarks/sc_calibration):
    #   tight >= 0.60    protease-inhibitor and core obligate interfaces
    #                    (trypsin-BPTI 2PTC 0.65, SGPB-OMTKY3 3SGB 0.66, histone H3-H4 0.61,
    #                    haemoglobin a1b1 0.61, D1.3 VH-VL 0.65)
    #   typical complex  all five antibody-lysozyme complexes (0.53-0.59), barnase-barstar
    #   0.50-0.60        0.59, GST and TIM dimers 0.58/0.57, colicin E9-Im9 0.56
    #   loose < 0.50     weak / transient complexes (cyt c peroxidase-cyt c 2PCC 0.43,
    #                    MADH-amicyanin 2MTA 0.44, FNR-ferredoxin 1EWY 0.42, CD2-CD58 1QA9
    #                    0.41, CheY-CheA 1A0O 0.48) and 16 of 20 unique crystal-lattice contacts.
    # 22 of 23 specific interfaces score >= 0.50 (the exception is haemoglobin a1b2, 0.49).
    # This implementation reads about 0.10 below Lawrence & Colman's sc program (their
    # oligomer 0.70-0.76, protease-inhibitor 0.70-0.74, antibody-antigen 0.64-0.68).
    SC_BANDS = [(0.60, 1.00, '#E8F0EA', 'tight'),
                (0.50, 0.60, '#F2F4EF', 'typical\ncomplex'),
                (0.00, 0.50, '#FAF3EA', 'loose')]
    SC_REF = None                      # no reference line: the class edges are the reference
    SC_MAX = 0.75

    if not ('sc' in S.columns and S.sc.notna().any()):
        RPT.skip('fig_packing', 'no shape complementarity in step 01 (it was run with --no-shape)')
    if 'sc' in S.columns and S.sc.notna().any():
        SHP = S.dropna(subset=['sc'])
        off = args.sc_offset
        order = list(SHP.groupby('ctg').sc.median().sort_values(ascending=False).index)
        # b plots Sc against buried area over the crystal benchmark: Sc rises with interface
        # size (rho ~0.6 over the benchmark), so a low Sc is read against interfaces of known
        # biology of the SAME size.
        _bench_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'benchmarks',
                                'sc_calibration', 'sc_calibration.csv')
        BEN = pd.read_csv(_bench_f) if os.path.exists(_bench_f) else None
        _bench2 = os.path.join(os.path.dirname(_bench_f), 'sc_reference.csv')
        if os.path.exists(_bench2):      # curated v1 + 159-crystal v2, validated lattice only
            BEN = pd.read_csv(_bench2)
        if BEN is not None:
            for col_, val_ in (('sampling', 'all'), ('contact_role', 'main')):
                if col_ not in BEN:
                    BEN[col_] = val_
            BEN['contact_role'] = BEN.contact_role.fillna('')
        BEN_CATS = [('homo-oligomer', 'homo-oligomer'), ('hetero-complex', 'hetero-complex'),
                    ('obligate', 'obligate oligomer'), ('enzyme-inhibitor', 'enzyme–inhibitor'),
                    ('antibody-antigen', 'antibody–antigen'), ('weak/transient', 'weak / transient'),
                    ('crystal contact', 'crystal lattice')]
        _two = BEN is not None
        fig = plt.figure(figsize=(7.2, 6.9 if _two else 3.6))
        gs = fig.add_gridspec(2 if _two else 1, 2, width_ratios=[1.15, 1.15], wspace=0.22,
                              hspace=0.85, left=0.085, right=0.975,
                              top=0.93, bottom=0.235 if _two else 0.31)

        def band_edges():
            for lo, hi, col, lab in SC_BANDS:
                yield max(0.0, lo - off), min(SC_MAX, hi - off), col, lab

        def bands(ax_, labels_at=None):
            for lo, hi, col, lab in band_edges():
                if hi > lo:
                    ax_.axhspan(lo, hi, facecolor=col, edgecolor='none', zorder=0)
                if 0 < lo < SC_MAX:
                    ax_.axhline(lo, color='white', lw=1.1, zorder=1)
            if labels_at is not None:                    # hung from the top of each zone
                for lo, hi, col, lab in band_edges():
                    if hi - lo > 0.045:
                        ax_.text(labels_at, hi - 0.012, lab, fontsize=5.4, color='#8A8A8A',
                                 ha='right', va='top', linespacing=1.25,
                                 multialignment='right', zorder=2)

        def strip(ax_, i, v, color, open_=False, s=11):
            jit = np.linspace(-0.19, 0.19, len(v)) if len(v) > 1 else np.array([0.0])
            if open_:
                ax_.scatter(i + jit, v, s=s, facecolor='white', edgecolor=color,
                            linewidth=0.8, zorder=4)
            else:
                ax_.scatter(i + jit, v, s=s, color=color, edgecolor='white',
                            linewidth=0.35, zorder=4)
            ax_.plot([i - 0.30, i + 0.30], [np.median(v)] * 2, color=fs.INK, lw=1.3, zorder=5)

        # Size x fit quadrants for the Sc-vs-area panels (benchmarks/reference_v2): contact-size
        # edges where a contact is 20 % and 80 % likely to be biological (239 / 814 A^2 per side)
        # and the loose / typical edge Sc 0.50. In the benchmark 71 % of main interfaces are
        # large and fitting, 37 % of lattice contacts small and loose.
        SZ_LO, SZ_HI, SC_CUT = 239.0, 814.0, 0.50

        def quadrants(ax_):
            y0 = max(0.0, SC_CUT - off)
            cells = [(1, SZ_LO, y0, SC_MAX, '#E4EDF6', 'small, tight'),
                     (SZ_LO, SZ_HI, y0, SC_MAX, '#F1F1EE', 'ambiguous size'),
                     (SZ_HI, 1e5, y0, SC_MAX, '#E1EEE1', 'biological-like'),
                     (1, SZ_LO, 0, y0, '#FAF0CC', 'lattice-like'),
                     (SZ_LO, SZ_HI, 0, y0, '#F1F1EE', ''),
                     (SZ_HI, 1e5, 0, y0, '#F7E5D8', 'large, loose')]
            for x0, x1, ya, yb, col, lab in cells:
                ax_.fill_between([x0, x1], ya, yb, color=col, lw=0, zorder=0)
            for x_ in (SZ_LO, SZ_HI):
                ax_.axvline(x_, color='white', lw=1.1, zorder=1)
            ax_.axhline(y0, color='white', lw=1.1, zorder=1)
            ax_.axhline(max(0.0, 0.60 - off), color='white', lw=0.6, ls=(0, (2, 2)), zorder=1)
            xl = ax_.get_xlim()
            for x0, x1, ya, yb, col, lab in cells:
                if not lab:
                    continue
                xa, xb = max(x0, xl[0]), min(x1, xl[1])
                top_ = yb > y0
                ax_.text(np.sqrt(xa * xb), (yb - 0.012) if top_ else (ya + 0.012), lab,
                         ha='center', va='top' if top_ else 'bottom', fontsize=5.0,
                         color='#7A7A7A', zorder=2)

        def sc_axis(ax_):
            ax_.set_ylim(0, SC_MAX)
            ax_.set_yticks(np.arange(0, SC_MAX + 0.01, 0.15))
            ax_.set_ylabel('shape complementarity  $S_\\mathrm{c}$')

        SHA = SHP[SHP.area > 0]
        xmin = max(10.0, min(100.0, SHA.area.min() * 0.75))
        xmax = max(3000.0, SHA.area.max() * 1.3)
        if _two:
            xmin = min(xmin, 0.75 * float(BEN.area.min()))
            xmax = max(xmax, 1.3 * float(BEN.area.max()))

        def area_axis(ax_):
            ax_.set_xscale('log')
            ax_.set_xlim(xmin, xmax)
            _ticks = [t_ for t_ in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
                      if xmin <= t_ <= xmax]
            if len(_ticks) < 3:
                _ticks = [t_ for t_ in (10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000,
                                        5000) if xmin <= t_ <= xmax]
            ax_.set_xticks(_ticks)
            ax_.set_xticklabels([f'{t_:,}' for t_ in _ticks])
            ax_.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
            ax_.set_xlabel('buried area per side (Å$^2$)')

        # ---- a: this model only, by interface category
        ax = fig.add_subplot(gs[0, 0])
        _xr = len(order) - 0.4 + 1.30
        bands(ax, labels_at=_xr - 0.08)
        for i, c in enumerate(order):
            strip(ax, i, SHP[SHP.ctg == c].sc.values, CATCOL[c])
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=38, ha='right', fontsize=5.9)
        ax.set_xlim(-0.62, _xr)
        sc_axis(ax)
        panel(ax, 'a', 'Surface fit of each interface')
        tidy(ax)

        # ---- b: this model only, against interface size
        ax2 = fig.add_subplot(gs[0, 1], sharey=ax)
        area_axis(ax2)
        quadrants(ax2)
        role_scatter(ax2, SHA.area, SHA.sc, SHA.ctg, SHA.contact_role)
        plt.setp(ax2.get_yticklabels(), visible=False)
        panel(ax2, 'b', 'Fit vs interface size')
        if len(SHA) >= 5 and SHA.area.nunique() > 2:
            from scipy.stats import spearmanr
            rho, _pv = spearmanr(np.log(SHA.area), SHA.sc)
            ax2.text(0.985, 0.12, f'this model: Spearman ρ = {rho:.2f} (n = {len(SHA)})',
                     transform=ax2.transAxes, fontsize=5.4, color='#666666', ha='right',
                     va='bottom')
        tidy(ax2)

        hh = [mpl.lines.Line2D([], [], marker='o', ls='', ms=4.2, mfc=CATCOL[c],
                               mec='white', mew=0.4, label=c) for c in order]
        groups = [('interface', hh), ('contact', ROLE_HANDLES)]
        if _two:
            # ---- c: the crystal benchmark by kind of complex, with this model beside it
            ax3 = fig.add_subplot(gs[1, 0])
            _xr3 = len(BEN_CATS) + 1 - 0.4 + 0.9
            bands(ax3, labels_at=_xr3 - 0.08)
            for i, (k, _lab) in enumerate(BEN_CATS):
                # lattice contacts > 670 A^2 were all measured, not sampled: keep the strip random
                vv = BEN[(BEN.category == k) & (BEN.sampling != 'all large lattice')]
                v = vv.sc.values
                if len(v):
                    if k == 'crystal contact':
                        strip(ax3, i, v, '#A8A8A8', open_=True)
                    else:                      # biological: main blue, secondary yellow
                        jit = np.linspace(-0.19, 0.19, len(v)) if len(v) > 1 else np.array([0.0])
                        ax3.scatter(i + jit, v, s=11, zorder=4, edgecolor='white', linewidth=0.35,
                                    color=[REF_SEC if r_ == 'secondary' else REF_MAIN
                                           for r_ in vv.contact_role])
                        ax3.plot([i - 0.30, i + 0.30], [np.median(v)] * 2, color=fs.INK, lw=1.3,
                                 zorder=5)
                    ax3.text(i, 0.015, f'{len(v)}', ha='center', va='bottom', fontsize=5.2,
                             color='#8A8A8A')
            _i = len(BEN_CATS)
            jit = np.linspace(-0.22, 0.22, len(SHP)) if len(SHP) > 1 else np.array([0.0])
            role_scatter(ax3, _i + jit, SHP.sc.values, SHP.ctg, SHP.contact_role, s=12)
            ax3.plot([_i - 0.30, _i + 0.30], [np.median(SHP.sc)] * 2, color=fs.INK, lw=1.3,
                     zorder=5)
            ax3.axvline(_i - 0.5, color='#CCCCCC', lw=0.6, ls=(0, (3, 2)), zorder=1)
            ax3.set_xticks(range(len(BEN_CATS) + 1))
            ax3.set_xticklabels([l_ for _k, l_ in BEN_CATS] + ['this model'], rotation=45,
                                ha='right', fontsize=5.9, rotation_mode='anchor')
            ax3.set_xlim(-0.62, _xr3)
            sc_axis(ax3)
            panel(ax3, 'c', 'Reference: crystal structures of known biology')
            tidy(ax3)
            # ---- d: this model against the benchmark, at the same interface size
            ax4 = fig.add_subplot(gs[1, 1], sharey=ax3)
            area_axis(ax4)
            quadrants(ax4)
            _lat = BEN.category == 'crystal contact'
            ax4.scatter(BEN.area[_lat], BEN.sc[_lat], s=12, facecolor='white',
                        edgecolor='#A8A8A8', linewidth=0.7, zorder=2)
            for r_, col_ in (('main', REF_MAIN), ('secondary', REF_SEC)):
                m_ = ~_lat & (BEN.contact_role == r_)
                ax4.scatter(BEN.area[m_], BEN.sc[m_], s=12, color=col_, edgecolor='white',
                            linewidth=0.3, zorder=3)
            role_scatter(ax4, SHA.area, SHA.sc, SHA.ctg, SHA.contact_role, s=20, zorder=5)
            plt.setp(ax4.get_yticklabels(), visible=False)
            panel(ax4, 'd', 'Reference: this model among the benchmark')
            tidy(ax4)
            groups.append((f'reference ({len(BEN)} crystal interfaces)', [
                mpl.lines.Line2D([], [], marker='o', ls='', ms=4.2, mfc=REF_MAIN,
                                 mec='white', label='biological, main'),
                mpl.lines.Line2D([], [], marker='o', ls='', ms=4.2, mfc=REF_SEC,
                                 mec='white', label='biological, secondary'),
                mpl.lines.Line2D([], [], marker='o', ls='', ms=4.2, mfc='white',
                                 mec='#A8A8A8', mew=0.8, label='crystal lattice (validated)')]))

        fig.text(0.085, 0.012,
                 'Classes calibrated with this code on crystal structures: tight ≥ 0.60 '
                 '(trypsin–BPTI 0.65), typical complex 0.50–0.60 (antibody–lysozyme '
                 '0.53–0.59), loose < 0.50\n(cyt c peroxidase–cyt c 0.43, CD2–CD58 0.41, '
                 'most crystal-lattice contacts). Values within ±0.02 of an edge are on the '
                 'edge.\nb, d: size × fit; size edges 239 / 814 Å$^2$ = 20 % / 80 % likely '
                 'biological. Main contact = at least half the largest contact of either chain;\n'
                 'secondary contacts (open) of real assemblies are often small or loose (benchmark: '
                 '30 % < 239 Å$^2$, 48 % S$_c$ < 0.50; main 0 % and 12 %).\nReference: 51 curated '
                 'interfaces plus 378 from 159 crystals, validated lattice contacts only '
                 '(benchmarks/reference_v2; numbers at the foot of c =\ninterfaces per group). Values '
                 'read ~0.10 below the original sc program; Sc does not predict affinity.',
                 fontsize=5.3, color='#8A8A8A', va='bottom', linespacing=1.5)
        add_header(fig, 'Interface packing', groups)
        save(fig, 'fig_packing')

# ============================================================ avidity
with RPT.guard('fig_avidity', ok_detail='written'):
    # Sc and the per-interface numbers describe ONE contact. A molecule held by many weak
    # contacts at once can be anchored more firmly than one held by a single good contact,
    # because the contacts act in parallel: to leave, it must break all of them together.
    # a/b accumulate the contacts of each category strongest-first (solvation term, then
    # specific bonds); c sums everything that must break together for one subunit, or for
    # all copies of one molecule, to leave the complex. Sums assume the partners move as
    # rigid bodies and the contacts act independently; they are not binding free energies.
    if not {'dg_solv', 'n_hbond', 'n_saltbridge'} <= set(S.columns):
        RPT.skip('fig_avidity', 'interfaces_summary.csv lacks dg_solv / bond counts')
        raise runlog.Skip()
    if len(S) < 3:
        RPT.skip('fig_avidity', f'only {len(S)} interface(s): nothing acts in parallel')
        raise runlog.Skip()
    AV = S.copy()
    _ss = collections.Counter()
    _LK = pd.read_csv('interface_links.csv') if os.path.exists('interface_links.csv') \
        else pd.DataFrame(columns=['kind', 'bonded', 'c1', 'c2'])
    if len(_LK) and 'kind' in _LK.columns:
        for _r in _LK.itertuples():
            if str(_r.kind) == 'disulfide' and bool(getattr(_r, 'bonded', True)):
                _ss[frozenset((_r.c1, _r.c2))] += 1
    AV['n_ss'] = [_ss.get(frozenset((a_, b_)), 0) for a_, b_ in zip(AV.c1, AV.c2)]
    AV['bonds'] = AV.n_hbond + AV.n_saltbridge + AV.n_ss
    AV['gain'] = -AV.dg_solv                        # favourable = positive
    order = list(AV.groupby('ctg').gain.sum().sort_values(ascending=False).index)
    def _cum(ax, col, ylab, letter, title, fmt):
        ends = []
        for c in order:
            v = np.sort(AV[AV.ctg == c][col].to_numpy(float))[::-1]
            y = np.concatenate([[0.0], np.cumsum(v)])
            x = np.arange(len(y))
            ax.plot(x, y, color=CATCOL[c], lw=1.5, zorder=3, solid_capstyle='round')
            ax.scatter(x[1:], y[1:], s=7, color=CATCOL[c], edgecolor='white',
                       linewidth=0.3, zorder=4)
            ends.append((x[-1], y[-1], c, x, y))
        ax.axhline(0, color='#BBBBBB', lw=0.6, zorder=1)
        ax.set_xlabel('contacts acting together (strongest first)')
        ax.set_ylabel(ylab)
        panel(ax, letter, title)
        xm = max(e[0] for e in ends)
        ax.set_xlim(0, xm * 1.22 + 1)
        _y0, _y1 = ax.get_ylim()
        ax.set_ylim(_y0, _y1 + (_y1 - _y0) * 0.08)
        # End labels sit level with the end of their own line and move only as far as
        # needed: away from labels whose text overlaps theirs horizontally, and off any
        # other curve that runs through the label (a short curve ending under a long one).
        span = (ax.get_ylim()[1] - ax.get_ylim()[0]) or 1.0
        hgt = span * 0.062                                   # label height, data units
        gap, wid = xm * 0.03, xm * 0.09                      # text start and width
        placed = []                                          # (x0, x1, y)
        for x_, y_, c, _x, _y in sorted(ends, key=lambda e: -e[1]):
            x0, x1 = x_ + gap, x_ + gap + wid
            def _free(yy):
                if any(not (x1 < a or x0 > b) and abs(yy - py) < hgt * 0.62 for a, b, py in placed):
                    return False
                xs = np.linspace(x0 - gap * 0.5, x1, 6)
                for ox, oy, oc, ex, ey in ends:
                    if oc == c:
                        continue
                    inside = (xs >= ex[0]) & (xs <= ex[-1])
                    if inside.any() and np.any(np.abs(np.interp(xs[inside], ex, ey) - yy)
                                               < hgt * 0.38):
                        return False
                return True
            yy = y_
            for k in range(1, 80):
                if _free(yy):
                    break
                for cand in (y_ - k * hgt * 0.25, y_ + k * hgt * 0.25):
                    if _free(cand):
                        yy = cand
                        break
                else:
                    continue
                break
            placed.append((x0, x1, yy))
            ax.text(x0, yy, fmt(y_), fontsize=5.2, va='center', ha='left',
                    color=tuple(0.62 * np.array(mpl.colors.to_rgb(CATCOL[c]))))
        tidy(ax)

    # ---- c / d: what must break together. Every row is a set of contacts that must all
    # break at once; bars are stacked by interface category (solvation: favourable to the
    # right, unfavourable to the left; bonds always to the right).
    AV['iid'] = np.arange(len(AV))
    _ENT = dict(zip(GEO.index, GEO.entity_name))
    _chains = sorted(set(AV.c1) | set(AV.c2))

    def _comp_label(cs):
        cnt = collections.Counter(_ENT.get(c, c) for c in cs)
        return ' + '.join(f'{v} {k}' for k, v in sorted(cnt.items(), key=lambda x: (-x[1], x[0])))

    def _assembly_splits(max_rows=16):
        """Take the model apart along whole symmetry orbits of interfaces, weakest first
        (median area), disulfide-carrying orbits last -- the order of step 05 -- and record
        every split: which pieces a parent falls into and which contacts that breaks. Rows
        follow the tree (each piece is followed by its own splits); symmetry-equivalent
        pieces are shown once with their number of copies."""
        covorb = set(AV.orbit[AV.n_ss > 0])
        med = AV.groupby('orbit').area.median()
        order_ = (sorted([k for k in med.index if k not in covorb], key=med.get)
                  + sorted(covorb, key=med.get))
        def comps(cut):
            par = {c: c for c in _chains}
            def f(x):
                while par[x] != x:
                    par[x] = par[par[x]]; x = par[x]
                return x
            for r_ in AV.itertuples():
                if r_.orbit not in cut:
                    par[f(r_.c1)] = f(r_.c2)
            g = collections.defaultdict(set)
            for c in _chains:
                g[f(c)].add(c)
            return [frozenset(v) for v in g.values()]
        prev = comps(set()); SPLIT = {}
        for i in range(1, len(order_) + 1):
            cur = comps(set(order_[:i]))
            for p in prev:
                kids = [c for c in cur if c <= p]
                if len(kids) < 2:
                    continue
                ke = {c: j for j, k in enumerate(kids) for c in k}
                idx = [r_.iid for r_ in AV.itertuples()
                       if r_.c1 in p and r_.c2 in p and ke[r_.c1] != ke[r_.c2]]
                SPLIT[p] = dict(kids=kids, idx=idx, covalent=order_[i - 1] in covorb)
            prev = cur
        out = []
        def emit(p, depth, copies):
            s = SPLIT.get(p)
            if s is None:
                return
            groups = collections.OrderedDict()
            for k in sorted(s['kids'], key=len, reverse=True):
                groups.setdefault((_comp_label(k), len(k)), []).append(k)
            kid_txt = ' + '.join(f'{len(v)}×({l})' if len(v) > 1 else f'({l})'
                                 for (l, _n), v in groups.items())
            out.append(dict(label=f'{_comp_label(p)} → {kid_txt}', depth=depth,
                            idx_sets=[s['idx']], copies=copies, kind='split',
                            covalent=s['covalent'], n_parent=len(p)))
            for (l, _n), v in groups.items():
                emit(v[0], depth + 1, copies * len(v))
        for root in comps(set()):
            emit(root, 0, 1)
        return out[:max_rows]

    def _row_from(idx_sets):
        """Mean over symmetry copies of the per-category sums of one set of contacts."""
        per = []
        for idx in idx_sets:
            d = AV.iloc[idx]
            per.append(dict(n=len(d), area=d.area.sum(), ss=int(d.n_ss.sum()),
                            gain=d.groupby('ctg').gain.sum().to_dict(),
                            bonds=d.groupby('ctg').bonds.sum().to_dict()))
        cats = sorted({c for p in per for c in p['gain']})
        return dict(n=np.mean([p['n'] for p in per]), area=np.mean([p['area'] for p in per]),
                    ss=np.mean([p['ss'] for p in per]),
                    gain={c: np.mean([p['gain'].get(c, 0.0) for p in per]) for c in cats},
                    bonds={c: np.mean([p['bonds'].get(c, 0) for p in per]) for c in cats})

    SPL = _assembly_splits()
    for r_ in SPL:
        r_.update(_row_from(r_['idx_sets']))
    SUB = []
    for x in ENVORD:
        ch = x[0]
        r_ = dict(label=f'one {ENVLAB.get(x, x)}', kind='subunit', depth=0, copies=1,
                  covalent=False)
        r_.update(_row_from([list(AV.iid[(AV.c1 == ch) | (AV.c2 == ch)])]))
        SUB.append(r_)
    if len(ENTS) == 2:
        sel = AV.e1 != AV.e2
        if sel.any():
            r_ = dict(label=f'{ENTS[0]} from {ENTS[1]}', kind='molecule', depth=0, copies=1,
                      covalent=False)
            r_.update(_row_from([list(AV.iid[sel])])); SUB.append(r_)
    elif len(ENTS) > 2:
        for e in ENTS:
            sel = (AV.e1 != AV.e2) & ((AV.e1 == e) | (AV.e2 == e))
            if sel.any():
                r_ = dict(label=f'all {e} vs rest', kind='molecule', depth=0, copies=1,
                          covalent=False)
                r_.update(_row_from([list(AV.iid[sel])])); SUB.append(r_)

    def _sums(rows_, key):
        for r_ in rows_:
            vals = [r_[key].get(c, 0.0) for c in order]
            r_['_pos_' + key] = float(sum(v for v in vals if v > 0))
            r_['_neg_' + key] = float(sum(v for v in vals if v < 0))

    def _stack(ax, rows_, key, yy):
        # squircle segments, as in the other bar figures; drawn after the limits are final
        # because the corner radius is set in points
        for y_, r_ in zip(yy, rows_):
            pos, neg = 0.0, 0.0
            for c in order:
                v = r_[key].get(c, 0.0)
                if abs(v) < 1e-9:
                    continue
                if v > 0:
                    fs.sbarh(ax, y_, v, left=pos, height=0.64, color=CATCOL[c], round_pt=1.6,
                             gap_pt=0.8, zorder=3); pos += v
                else:
                    fs.sbarh(ax, y_, -v, left=neg + v, height=0.64, color=CATCOL[c],
                             round_pt=1.6, gap_pt=0.8, zorder=3); neg += v

    def _panel(axs_, axb_, rows_, letter, title, show_x):
        yy = np.arange(len(rows_))[::-1]
        _sums(rows_, 'gain'); _sums(rows_, 'bonds')
        for ax in (axs_, axb_):
            ax.set_ylim(-0.6, len(rows_) - 0.4); ax.set_yticks([])
            # the zero line is this panel's y axis: drawn in front of the bars
            ax.axvline(0, color='#888888', lw=0.7, zorder=6); tidy(ax)
            ax.spines['left'].set_visible(False)
        gmax = max([r_['_pos_gain'] for r_ in rows_] + [1.0])
        gmin = min([r_['_neg_gain'] for r_ in rows_] + [0.0])
        bmax = max([r_['_pos_bonds'] for r_ in rows_] + [1.0])
        axs_.set_xlim(gmin * 1.15, gmax * 1.38); axb_.set_xlim(0, bmax * 1.42)
        for ax in (axs_, axb_):                    # no tick labels outside the panel
            _lo, _hi = ax.get_xlim()
            ax.set_xticks([t_ for t_ in mpl.ticker.MaxNLocator(4).tick_values(_lo, _hi)
                           if _lo <= t_ <= _hi])
        fig.canvas.draw()
        _stack(axs_, rows_, 'gain', yy); _stack(axb_, rows_, 'bonds', yy)
        for y_, r_ in zip(yy, rows_):
            axs_.text(r_['_pos_gain'] + gmax * 0.02, y_, f"{(r_['_pos_gain'] + r_['_neg_gain']) + 0.0:.0f}".replace('-0', '0') if abs(r_['_pos_gain'] + r_['_neg_gain']) < 0.5 else f"{r_['_pos_gain'] + r_['_neg_gain']:.0f}",
                      fontsize=5.0, color='#444444', va='center', ha='left')
            _b = sum(r_['bonds'].values())
            _t = f"{_b:.0f}" + (f" ({r_['ss']:.0f} S–S)" if r_['ss'] else '')
            axb_.text(r_['_pos_bonds'] + bmax * 0.02, y_, _t, fontsize=5.0, color='#444444',
                      va='center', ha='left')
            _lab = r_['label']
            _ext = (f"   {r_['n']:.0f} contact{'s' if round(r_['n']) != 1 else ''}"
                    f" · {r_['area']:,.0f} Å²")
            if r_.get('copies', 1) > 1:
                _ext += f" · ×{r_['copies']}"
            if r_.get('covalent'):
                _ext += ' · cuts S–S'
            axs_.text(0.012 + 0.016 * r_['depth'], y_, ('└ ' if r_['depth'] else '') + _lab,
                      transform=mpl.transforms.blended_transform_factory(
                          fig.transFigure, axs_.transData),
                      fontsize=5.2, color=fs.INK, va='center', ha='left')
            axb_.text(1.0, y_, _ext, transform=mpl.transforms.blended_transform_factory(
                          axb_.transAxes, axb_.transData),
                      fontsize=4.9, color='#777777', va='center', ha='left')
        if show_x:
            axs_.set_xlabel('−ΣΔG$_\\mathrm{solv}$ (kcal/mol)')
            axb_.set_xlabel('Σ specific bonds')
        panel(axs_, letter, title)
        if (np.array([r_['kind'] for r_ in rows_]) == 'molecule').any() and \
           (np.array([r_['kind'] for r_ in rows_]) == 'subunit').any():
            _sep = yy[[r_['kind'] == 'molecule' for r_ in rows_]].max() + 0.5
            for ax in (axs_, axb_):
                ax.axhline(_sep, color='#CCCCCC', lw=0.6, ls=(0, (3, 2)))


    _nc, _nd = max(len(SPL), 1), len(SUB)
    _hc = 0.165 * _nc + 0.30; _hd = 0.165 * _nd + 0.30
    _FH = 0.30 + 1.75 + 0.75 + _hc + 0.55 + _hd + 0.95
    fig = plt.figure(figsize=(7.2, _FH))
    _y = _FH - 0.30 - 1.75
    axa = fig.add_axes([0.085, _y / _FH, 0.375, 1.75 / _FH])
    axb = fig.add_axes([0.575, _y / _FH, 0.375, 1.75 / _FH])
    _L, _W1, _G, _W2 = 0.405, 0.16, 0.035, 0.16
    _y -= 0.75 + _hc
    axcs = fig.add_axes([_L, _y / _FH, _W1, _hc / _FH])
    axcb = fig.add_axes([_L + _W1 + _G, _y / _FH, _W2, _hc / _FH])
    _y -= 0.55 + _hd
    axds = fig.add_axes([_L, _y / _FH, _W1, _hd / _FH])
    axdb = fig.add_axes([_L + _W1 + _G, _y / _FH, _W2, _hd / _FH])
    _cum(axa, 'gain', '−ΣΔG$_\\mathrm{solv}$ (kcal/mol)', 'a', 'Solvation, in parallel',
         lambda v: f'{v:.0f}')
    _cum(axb, 'bonds', 'Σ specific bonds', 'b', 'Specific bonds, in parallel',
         lambda v: f'{v:.0f}')


    if SPL:
        _panel(axcs, axcb, SPL, 'c', 'Splitting the assembly, largest pieces first', True)
    else:
        for ax in (axcs, axcb):
            ax.axis('off')
    _panel(axds, axdb, SUB, 'd', 'Freeing one subunit, or all copies of one molecule', True)

    hh = [mpl.lines.Line2D([], [], color=CATCOL[c], lw=1.6, marker='o', ms=3,
                           mec='white', mew=0.3, label=c) for c in order]
    fig.text(0.085, 0.012,
             'c, d: one row = everything that must break together; bars split by interface '
             'category; ×n = the same split happens in n symmetry copies (values per copy).\n'
             'Specific bonds = hydrogen bonds + salt bridges + disulfides. ΔG$_\\mathrm{solv}$: '
             'Eisenberg–McLachlan solvation term only (no hydrogen-bond, electrostatic or '
             'entropy terms).\nSums assume rigid partners and independent contacts: they rank '
             'how much must break together, they are not binding free energies.\nCurves end at '
             'the total for all copies in the model.',
             fontsize=5.2, color='#8A8A8A', va='bottom', linespacing=1.5)
    AV.to_csv('interface_avidity.csv', index=False,
              columns=['c1', 'c2', 'ctg', 'area', 'dg_solv', 'n_hbond', 'n_saltbridge',
                       'n_ss', 'bonds', 'sc'] if 'sc' in AV.columns else None)
    _rows = []
    for r_ in SPL + SUB:
        _rows.append(dict(kind=r_['kind'], depth=r_['depth'], label=r_['label'],
                          copies=r_.get('copies', 1), contacts=r_['n'], area=r_['area'],
                          minus_dG_solv=sum(r_['gain'].values()),
                          specific_bonds=sum(r_['bonds'].values()), disulfides=r_['ss'],
                          needs_reduction=r_.get('covalent', False),
                          by_category='; '.join(f"{c} {r_['gain'].get(c, 0):.1f} kcal/{r_['bonds'].get(c, 0):.0f} b"
                                                for c in order if c in r_['gain'])))
    pd.DataFrame(_rows).to_csv('avidity_cuts.csv', index=False)
    add_header(fig, 'Interface avidity', [('interface', hh)])
    save(fig, 'fig_avidity')

# ============================================================ assembly context
with RPT.guard('fig_assembly_context', ok_detail='written'):
    # a: is each subunit folded on its own? A_rel against the arm index (step 02,
    #    chain_folding.csv), over reference subunits of known solution behaviour.
    # b: how large is each contact? Buried area per contact against the crystal-lattice
    #    range of the crystal benchmark (benchmarks/reference_v2); the zones are where a contact is less than
    #    20 % (< 239 A^2) or more than 80 % (> 814 A^2) likely to be biological.
    if not os.path.exists('chain_folding.csv'):
        RPT.skip('fig_assembly_context', 'chain_folding.csv missing: re-run step 02')
        raise runlog.Skip()
    CF = pd.read_csv('chain_folding.csv', dtype={'chain': str})
    _rf = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'benchmarks',
                       'assembly_context', 'reference_chains.csv')
    REFC = pd.read_csv(_rf) if os.path.exists(_rf) else None
    # zone edges: a contact of this size is 20 % / 80 % likely to be biological (class-balanced
    # logistic fit on 243 biological and 946 validated lattice contacts, benchmarks/reference_v2)
    LAT_CUT, LAT_MAX = 239.0, 814.0
    SZ = S.copy()
    SZ['size_class'] = np.where(SZ.area < LAT_CUT, 'lattice-like (< 239 Å² per side)',
                                np.where(SZ.area <= LAT_MAX, 'ambiguous (239–814 Å²)',
                                         'biological-like (> 814 Å²)'))
    SZ[['c1', 'c2', 'ctg', 'area', 'n_hbond', 'n_saltbridge', 'size_class', 'rel_to_largest',
        'contact_role']].to_csv('interface_size_flags.csv', index=False)

    _cf = os.path.join(os.path.dirname(_rf), 'crystal_contacts.csv')
    XTL = pd.read_csv(_cf) if os.path.exists(_cf) else None
    _two = REFC is not None or XTL is not None
    fig = plt.figure(figsize=(7.2, 6.9 if _two else 3.5))
    gs = fig.add_gridspec(2 if _two else 1, 2, width_ratios=[1.0, 1.0], wspace=0.34,
                          hspace=0.62, left=0.095, right=0.975, top=0.93,
                          bottom=0.215 if _two else 0.30)

    # ---- shared axes for a and c (subunit folding)
    _xr = [0.88, 1.95]
    if len(CF):
        _xr = [min(0.88, CF.a_rel.min() - 0.05), max(1.95, CF.a_rel.max() + 0.08)]
    _yr = [-0.03, max(0.8, float(CF.arm_index.max()) + 0.1 if len(CF) else 0.8)]
    # A_rel zones from the reference benchmark (benchmarks/reference_v2): below 1.20 lie 75 of
    # 77 chains that fold alone and 1 of 20 that are disordered alone; at or above 1.30, 16 of
    # those 20 and no chain that folds alone.
    AREL_LO, AREL_HI = 1.20, 1.30
    _trf = None

    def fold_axis(ax_):
        _t = mpl.transforms.blended_transform_factory(ax_.transData, ax_.transAxes)
        for lo, hi, col, lab in [(_xr[0] - 1, AREL_LO, '#E8F0EA', 'folds\nalone'),
                                 (AREL_LO, AREL_HI, '#F2F4EF', ''),
                                 (AREL_HI, _xr[1] + 1, '#FAF3EA', 'needs\npartners')]:
            ax_.axvspan(lo, hi, color=col, lw=0, zorder=0)
            if lab:
                ax_.text(max(lo, _xr[0]) + 0.015 if lo > _xr[0] else _xr[0] + 0.015, 0.97, lab,
                         transform=_t, ha='left', va='top', fontsize=5.2, color='#8A8A8A',
                         linespacing=1.2)
        for x_ in (AREL_LO, AREL_HI):
            ax_.axvline(x_, color='white', lw=1.1, zorder=1)
        ax_.set_xlim(*_xr); ax_.set_ylim(*_yr)
        ax_.set_xlabel('relative surface of the subunit alone, A$_{rel}$')
        ax_.set_ylabel('arm index')

    def model_points(ax_, ms=5.5):
        hm_ = []
        if CHAIN_BUDGET:                 # one point per chain, in the chain colours
            for r_ in CF.itertuples():
                c_ = str(r_.chain)
                col = CHAINCOL.get(c_, DARK.get(r_.entity_name, '#444444'))
                ax_.plot(r_.a_rel, r_.arm_index, 's', color=col, ms=ms, zorder=5,
                         mec='white', mew=0.5)
                hm_.append(mpl.lines.Line2D([], [], marker='s', color=col, ms=5, lw=0,
                                            label=CHAINLAB.get(c_, c_)))
            return hm_
        for e, g in CF.groupby('environment', sort=False):
            ent_ = g.entity_name.iloc[0]
            col = ENVCOL.get(e, DARK.get(ent_, '#444444')) \
                if len(set(CF.entity_name)) < len(set(CF.environment)) else DARK.get(ent_, '#444444')
            ax_.plot([g.a_rel.min(), g.a_rel.max()], [g.arm_index.mean()] * 2, color=col, lw=1.4,
                     zorder=4, solid_capstyle='round')
            ax_.plot(g.a_rel.mean(), g.arm_index.mean(), 's', color=col, ms=ms, zorder=5,
                     mec='white', mew=0.5)
            hm_.append(mpl.lines.Line2D([], [], marker='s', color=col, ms=5, lw=1.4,
                                        label=ENVLAB.get(e, e)))
        return hm_

    # ---- a: this model only
    ax = fig.add_subplot(gs[0, 0])
    fold_axis(ax)
    hm = model_points(ax)
    panel(ax, 'a', 'Subunit folding on assembly')
    tidy(ax)

    # ---- shared axes for b and d (contact size)
    SIZE_ZONES = [(0.0, LAT_CUT, '#FAF0CC', 'lattice-like'),
                  (LAT_CUT, LAT_MAX, '#F1F1EE', 'ambiguous'),
                  (LAT_MAX, np.inf, '#E1EEE1', 'biological-like')]
    ytop = max(float(SZ.area.max()) if len(SZ) else 0.0, 800.0)
    if XTL is not None:      # a few huge reference contacts would squash the zones: cap at the 98th %
        ytop = max(ytop, float(XTL.area.quantile(0.98)))
    ytop *= 1.30

    def size_axis(ax_, xlab_at):
        for lo, hi, col, lab in SIZE_ZONES:
            ax_.axhspan(lo, min(hi, ytop), facecolor=col, edgecolor='none', zorder=0)
            if lo > 0:
                ax_.axhline(lo, color='white', lw=1.1, zorder=1)
        for lo, hi, col, lab in SIZE_ZONES:
            if lo == 0:                                # bottom zone: label at its foot
                y_, va_ = ytop * 0.015, 'bottom'
            elif min(hi, ytop) - lo < ytop * 0.08:     # thin zone: label centred in it
                y_, va_ = (lo + min(hi, ytop)) / 2, 'center'
            else:                                      # hung from the top, below the bond row
                y_, va_ = min(hi, ytop * 0.90) - ytop * 0.012, 'top'
            ax_.text(xlab_at, y_, lab, fontsize=5.4, color='#8A8A8A', ha='right',
                     va=va_, linespacing=1.25, multialignment='right', zorder=2)
        ax_.set_ylim(0, ytop)
        ax_.set_yticks([t_ for t_ in mpl.ticker.MaxNLocator(5).tick_values(0, ytop)
                        if t_ <= ytop * 0.86])
        ax_.set_ylabel('buried area per contact\n(Å$^2$ per side; top row: bonds per 1000 Å$^2$)',
                       fontsize=6.6, linespacing=1.3)

    def bond_row(ax_, i, area, bonds):
        bd = 1000 * float(np.sum(bonds)) / max(float(np.sum(area)), 1e-9)
        ax_.text(i, ytop * 0.985, f'{bd:.0f}', ha='center', va='top', fontsize=5.6,
                 color='#555555', zorder=3)

    # ---- b: this model only
    ax2 = fig.add_subplot(gs[0, 1])
    cats_ = list(SZ.groupby('ctg').area.median().sort_values(ascending=False).index)
    rng_ = np.random.default_rng(1)
    _xb = len(cats_) - 0.4 + 1.25
    size_axis(ax2, _xb - 0.08)
    for i, c in enumerate(cats_):
        t = SZ[SZ.ctg == c]
        role_scatter(ax2, i + rng_.uniform(-0.22, 0.22, len(t)), t.area, t.ctg, t.contact_role,
                     s=11, zorder=3)
        ax2.plot([i - 0.28, i + 0.28], [t.area.median()] * 2, color=fs.INK, lw=1.1, zorder=4)
        bond_row(ax2, i, t.area, t.n_hbond + t.n_saltbridge)
    ax2.set_xticks(range(len(cats_)))
    ax2.set_xticklabels([f'{c} ({(SZ.ctg == c).sum()})' for c in cats_], rotation=36, ha='right',
                        fontsize=5.9, rotation_mode='anchor')
    ax2.set_xlim(-0.8, _xb)
    panel(ax2, 'b', 'Buried area of each contact')
    tidy(ax2)
    hb_ = [mpl.lines.Line2D([], [], marker='o', ls='', ms=4.2, mfc=CATCOL[c], mec='white',
                            mew=0.4, label=c) for c in cats_]

    hr = []
    if _two:
        # ---- c: reference subunits of known solution behaviour, with this model on top
        _REFSTY = {'oligomer, subunit folded alone': dict(marker='o', mfc='#8F8F8F', mec='#8F8F8F'),
                   'folded partner': dict(marker='o', mfc='#C8C8C8', mec='#C8C8C8'),
                   'tail-tube protein, monomeric alone': dict(marker='^', mfc='white', mec='#6F6F6F'),
                   'histone fold, unfolded alone': dict(marker='D', mfc='white', mec='#6F6F6F'),
                   'folds on binding': dict(marker='s', mfc='white', mec='#6F6F6F')}
        _NOLABEL = {'folds on binding', 'folded partner'}     # markers only: names would crowd
        # fixed reference points, so their labels are placed by hand to stay clear of each other
        _REFOFF = {'Hb': (-0.014, 0.016, 'right'), '20S β': (-0.014, -0.018, 'right'),
                   'Hcp1': (0.014, -0.012, 'left'), 'ferritin': (-0.014, 0.0, 'right'),
                   '20S α': (0.014, 0.012, 'left'), 'GroEL': (0.014, 0.0, 'left'),
                   'P74-26 TTP': (-0.014, 0.0, 'right'), 'λ gpV (7T2E)': (-0.014, 0.0, 'right'),
                   'λ gpV (7T4F)': (0.014, 0.012, 'left'), 'SPP1 TTP': (0.014, -0.012, 'left'),
                   'YSD1 TTP': (0.0, -0.034, 'center'), 'H3': (0.014, 0.0, 'left'),
                   'H4': (0.0, -0.034, 'center'), 'H2A': (0.0, -0.034, 'center'),
                   'H2B': (0.014, 0.0, 'left')}
        ax3 = fig.add_subplot(gs[1, 0])
        fold_axis(ax3)
        if REFC is not None:
            for grp, sty in _REFSTY.items():
                g = REFC[REFC.group == grp]
                for r in g.itertuples():
                    ax3.plot(r.a_rel, r.arm_index, ls='', ms=4.2, mew=0.8, zorder=3, **sty)
                    if grp in _NOLABEL:
                        continue
                    dx, dy, ha = _REFOFF.get(r.name, (0.014, 0.0, 'left'))
                    ax3.text(r.a_rel + dx, r.arm_index + dy, r.name, fontsize=4.8,
                             color='#7A7A7A', va='center', ha=ha, zorder=6)
                if len(g):
                    hr.append(mpl.lines.Line2D([], [], ls='', ms=4.2, mew=0.8, label=grp, **sty))
        model_points(ax3, ms=4.6)
        panel(ax3, 'c', 'Reference: subunits of known solution state')
        tidy(ax3)

        # ---- d: crystal contacts of known biology, with this model beside them
        ax4 = fig.add_subplot(gs[1, 1])
        XC = [('homo-oligomer', 'homo-oligomer', 'biological'),
              ('hetero-complex', 'hetero-complex', 'biological'),
              ('obligate', 'obligate oligomer', 'biological'),
              ('enzyme-inhibitor', 'enzyme–inhibitor', 'biological'),
              ('antibody-antigen', 'antibody–antigen', 'biological'),
              ('weak/transient', 'weak / transient', 'biological'),
              (None, 'crystal lattice', 'lattice')]
        _xd = len(XC) + 1 - 0.4 + 1.25
        size_axis(ax4, _xd - 0.08)
        labs_ = []
        if XTL is not None:
            for i, (k, lab, tr) in enumerate(XC):
                v = XTL[(XTL.truth == tr) & ((XTL['class'] == k) if k else True)]
                if not len(v):
                    labs_.append(lab); continue
                _over = int((v.area > ytop * 0.86).sum())     # above the plotted range
                v = v[v.area <= ytop * 0.86]
                jit = rng_.uniform(-0.22, 0.22, len(v))
                if _over:
                    ax4.text(i, ytop * 0.905, f'+{_over}', ha='center', va='center',
                             fontsize=5.0, color='#8A8A8A', zorder=3)
                if tr == 'lattice':
                    ax4.scatter(i + jit, v.area, s=9, facecolor='white', edgecolor='#A8A8A8',
                                linewidth=0.7, zorder=3)
                else:                          # biological: main blue, secondary yellow
                    _rc = v.contact_role if 'contact_role' in v else pd.Series('main', v.index)
                    ax4.scatter(i + jit, v.area, s=10, edgecolor='white', linewidth=0.3, zorder=3,
                                color=[REF_SEC if r_ == 'secondary' else REF_MAIN for r_ in _rc])
                ax4.plot([i - 0.28, i + 0.28], [v.area.median()] * 2, color=fs.INK, lw=1.1,
                         zorder=4)
                bond_row(ax4, i, v.area, v.n_hbond + v.n_salt)
                labs_.append(f'{lab} ({len(v) + _over})')
        _i = len(XC)
        role_scatter(ax4, _i + rng_.uniform(-0.22, 0.22, len(SZ)), SZ.area, SZ.ctg,
                     SZ.contact_role, s=11, zorder=3)
        ax4.plot([_i - 0.28, _i + 0.28], [SZ.area.median()] * 2, color=fs.INK, lw=1.1, zorder=4)
        bond_row(ax4, _i, SZ.area, SZ.n_hbond + SZ.n_saltbridge)
        ax4.axvline(_i - 0.5, color='#CCCCCC', lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax4.set_xticks(range(len(XC) + 1))
        ax4.set_xticklabels(labs_ + [f'this model ({len(SZ)})'], rotation=36, ha='right',
                            fontsize=5.9, rotation_mode='anchor')
        ax4.set_xlim(-0.8, _xd)
        panel(ax4, 'd', 'Reference: crystal contacts of known biology')
        tidy(ax4)

    fig.text(0.095, 0.012, ('a, c: one square per chain. ' if CHAIN_BUDGET else
                            'a, c: squares = mean of the copies of each environment, line = their '
                            'range. ') + 'A$_{rel}$ (Marsh & Teichmann 2011) is computed on the whole chain and\ncatches '
             'helical folding on assembly; the arm index counts only interface contacts and catches '
             'extended arms and strands. A$_{rel}$ zones from\n97 reference chains: < 1.20 folds alone, '
             '≥ 1.30 needs partners. b, d: every contacting chain pair; filled = main contact (at least '
             'half the largest contact\nof either chain), open = secondary. Zone edges from 174 '
             'crystals (243 biological, 946 validated lattice contacts): a contact is 20 % likely to be '
             'biological\nat 239 Å$^2$ and 80 % at 814 Å$^2$. Secondary contacts of real assemblies are '
             'often lattice-like (30 %); +n = reference contacts above the axis.',
             fontsize=5.2, color='#8A8A8A', ha='left', va='bottom', linespacing=1.4)
    groups_ = [('subunits (this model)', hm), ('contacts (this model)', hb_ + ROLE_HANDLES)]
    if hr:
        groups_.append(('reference subunits', hr))
    if XTL is not None:
        groups_.append(('reference contacts', [
            mpl.lines.Line2D([], [], marker='o', ls='', ms=4.2, mfc=REF_MAIN, mec='white',
                             label='biological, main'),
            mpl.lines.Line2D([], [], marker='o', ls='', ms=4.2, mfc=REF_SEC, mec='white',
                             label='biological, secondary'),
            mpl.lines.Line2D([], [], marker='o', ls='', ms=4.2, mfc='white', mec='#A8A8A8',
                             mew=0.8, label='crystal lattice (validated)')]))
    add_header(fig, 'Assembly context: folding on assembly and contact size', groups_, maxrows=3)
    save(fig, 'fig_assembly_context')

# ============================================================ all interfaces
with RPT.guard('figS1_contact_maps_all', ok_detail='written'):
    REPs = REP.sort_values('area', ascending=False).reset_index(drop=True)
    if len(REPs) <= 3:
        # fig_contact_maps already draws the three largest maps at full size
        RPT.skip('figS1_contact_maps_all', f'only {len(REPs)} interface(s): all already in fig_contact_maps')
        raise runlog.Skip()
    ncol = 5; nrow = int(np.ceil(len(REPs) / ncol))
    # Margins in inches, not in figure fractions: with one or two rows a fractional margin
    # is only a few points and the panel titles and the footnote collide with the axes.
    _FH = 1.42 * nrow + 0.86
    fig, axs = plt.subplots(nrow, ncol, figsize=(7.2, _FH), squeeze=False)
    fig.subplots_adjust(left=0.035, right=0.995, top=1 - 0.34 / _FH, bottom=0.52 / _FH,
                        wspace=0.42, hspace=0.80)
    fig.canvas.draw()
    for k in range(nrow * ncol):
        ax = axs[k // ncol][k % ncol]
        if k >= len(REPs):
            ax.axis('off'); continue
        r = REPs.iloc[k]
        pm, l1, l2 = draw_map(ax, r.c1, r.c2, tick_every=4)
        if pm is None:
            ax.axis('off'); continue
        ax.set_title(f'{r.c1}–{r.c2}  ·  {r.ctg}\n{r.area:.0f} Å$^2$', fontsize=5.6,
                     loc='left', pad=2, color=fs.INK)
        for lbl in ax.get_yticklabels():
            lbl.set_color(DARK[prot[r.c1]]); lbl.set_fontsize(4.2)
        for lbl in ax.get_xticklabels():
            lbl.set_color(DARK[prot[r.c2]]); lbl.set_fontsize(4.2)
    # The caveat goes on its own line: added to the end, the footnote runs off both edges.
    _foot = ('interface residues only; y = first chain, x = second · outlined cell = salt bridge'
             '  ● hydrogen bond  △ aromatic stacking / cation–π · hue = y-axis protein')
    if LOWCONF:
        _foot += f'\nbond assignments {LOWTXT}'
    fig.text(0.5, 0.045 / _FH, _foot, ha='center', va='bottom', fontsize=5.4,
             color='#666666', linespacing=1.4)
    save(fig, 'figS1_contact_maps_all')
    print('ALL FIGURES DONE')

# ============================================================ interaction networks
with RPT.guard('fig_interaction_networks', ok_detail='written'):
    # One panel per SYMMETRY-UNIQUE interface, drawn from its representative chain pair, so
    # a 30-chain assembly with 105 contacts produces a few readable diagrams instead of a
    # hundred near-identical ones. Residues are nodes; every specific interaction is an
    # edge, coloured as in the footprint track. Covalent links are drawn whatever their
    # number, because one disulfide matters more than ten van der Waals contacts.
    LINKS = pd.read_csv('interface_links.csv') if os.path.exists('interface_links.csv') \
        else pd.DataFrame(columns=['kind', 'bonded', 'c1', 'resi1', 'resn1', 'c2', 'resi2', 'resn2'])
    COVAL = fs.COVALENT
    PHOBCOL = fs.INTCOL['phob']            # same colour as the footprint track and the renders
    PHOB = pd.read_csv('interface_hydrophobic.csv') if os.path.exists('interface_hydrophobic.csv') \
        else pd.DataFrame(columns=['c1', 'c2', 'ri1', 'rn1', 'ri2', 'rn2', 'n_contacts'])


    def edges_for(c1, c2):
        """Every interaction between this chain pair: specific, covalent and hydrophobic."""
        out, cov, phob = [], [], []
        for _, r in B[((B.c1 == c1) & (B.c2 == c2)) | ((B.c1 == c2) & (B.c2 == c1))].iterrows():
            a = (r.ri1, r.rn1, r.ri2, r.rn2) if r.c1 == c1 else (r.ri2, r.rn2, r.ri1, r.rn1)
            out.append((int(a[0]), a[1], int(a[2]), a[3], KINDMAP.get(r.kind, 'hbond'),
                        float(r.dist)))
        if len(AR):
            for _, r in AR[((AR.c1 == c1) & (AR.c2 == c2)) |
                           ((AR.c1 == c2) & (AR.c2 == c1))].iterrows():
                a = (r.ri1, r.rn1, r.ri2, r.rn2) if r.c1 == c1 else (r.ri2, r.rn2, r.ri1, r.rn1)
                out.append((int(a[0]), a[1], int(a[2]), a[3], KINDMAP.get(r.kind, 'stack'),
                            float(r.dist)))
        if len(LINKS):
            L = LINKS[(LINKS.kind.isin(['disulfide', 'isopeptide'])) & (LINKS.bonded == True)]
            for _, r in L[((L.c1 == c1) & (L.c2 == c2)) | ((L.c1 == c2) & (L.c2 == c1))].iterrows():
                a = (r.resi1, r.resn1, r.resi2, r.resn2) if r.c1 == c1 else \
                    (r.resi2, r.resn2, r.resi1, r.resn1)
                cov.append((int(a[0]), a[1], int(a[2]), a[3], r.kind, float(r.distance)))
        if len(PHOB):
            P = PHOB[((PHOB.c1 == c1) & (PHOB.c2 == c2)) | ((PHOB.c1 == c2) & (PHOB.c2 == c1))]
            for _, r in P[P.n_contacts >= args.phobic_min].iterrows():
                a = (r.ri1, r.rn1, r.ri2, r.rn2) if r.c1 == c1 else (r.ri2, r.rn2, r.ri1, r.rn1)
                phob.append((int(a[0]), a[1], int(a[2]), a[3], 'phobic', int(r.n_contacts)))
        return out, cov, phob


    DMIN, DMAX, LWMAX, LWMIN = 2.4, 4.2, 1.9, 0.55


    def lw_for_distance(d):
        """Shorter bond, thicker line. Bond strength falls off steeply with distance, so a
    2.6 A hydrogen bond should not look the same as a 3.4 A one. The mapping is linear
    between DMIN and DMAX and is drawn as a tapered wedge in the figure legend."""
        return float(np.interp(d, [DMIN, DMAX], [LWMAX, LWMIN]))


    def draw_network(ax, c1, c2, ctg, area, eds, cov, phob):
        allm = eds + cov + phob
        left = sorted({(e[0], e[1]) for e in allm})
        right = sorted({(e[2], e[3]) for e in allm})
        n = max(len(left), len(right), 1)
        fsz = 6.0 if n <= 12 else (5.2 if n <= 20 else 4.4)
        ypos = lambda lst: {k: (1.0 - (i + 0.5) / max(len(lst), 1)) for i, k in enumerate(lst)}
        yl, yr = ypos(left), ypos(right)
        xl, xr = 0.20, 0.80
        for a_i, a_n, b_i, b_n, _k, nc in phob:
            ax.plot([xl, xr], [yl[(a_i, a_n)], yr[(b_i, b_n)]], lw=float(np.interp(nc, [3, 12], [0.5, 1.5])),
                    color=PHOBCOL, alpha=0.55, zorder=0, solid_capstyle='round')
        for a_i, a_n, b_i, b_n, kind, d in eds:
            ax.plot([xl, xr], [yl[(a_i, a_n)], yr[(b_i, b_n)]], lw=lw_for_distance(d),
                    color=fs.INTCOL.get(kind, '#999999'), zorder=1, solid_capstyle='round',
                    alpha=0.92)
        for a_i, a_n, b_i, b_n, kind, d in cov:
            ax.plot([xl, xr], [yl[(a_i, a_n)], yr[(b_i, b_n)]], lw=2.6, color=COVAL,
                    zorder=2, solid_capstyle='round')
        for lst, x, yy, ch, ha in [(left, xl, yl, c1, 'right'), (right, xr, yr, c2, 'left')]:
            col = CHAINCOL.get(ch, ENVCOL.get(env_of.get(ch), '#999999'))
            for k in lst:
                ax.scatter([x], [yy[k]], s=64, color=col, edgecolor='white', linewidth=0.7,
                           zorder=3)
                ax.text(x + (-0.045 if ha == 'right' else 0.045), yy[k],
                        f'{ONE.get(k[1], k[1])}{k[0]}', fontsize=fsz, ha=ha, va='center',
                        color=fs.INK, zorder=4)
        ax.set_xlim(-0.08, 1.08); ax.set_ylim(-0.06, 1.06); ax.axis('off')
        # chain letter AND its symmetry environment: with several conformers of one protein,
        # the chain alone does not say which fold is being shown
        # Each column header has only half a panel of clear width — barely more than a word.
        # A short environment still fits there; a homo-oligomer's 36 chains do not, in any
        # wrapping, so the equivalence moves to the panel title, which has the full width.
        _env = env_of.get(c1, c1)
        _long = len(_env) > 6
        for x, ch in ((xl, c1), (xr, c2)):
            _h = ch if _long else f'{ch}  ({"/".join(env_of.get(ch, ch))})'
            ax.text(x, 1.012, _h, fontsize=6.0, ha='center', va='bottom', color=fs.INK,
                    fontweight='bold')
        _ttl = (f'{ctg}\n{area:.0f} Å$^2$  ·  {len(eds) + len(cov)} bonds'
                + (f'  ·  {len(phob)} apolar' if phob else ''))
        if _long:
            _ttl += f'\neach chain 1 of {len(_env)} equivalent copies'
        ax.set_title(_ttl, fontsize=6.5, loc='center', pad=12, color=fs.INK, linespacing=1.45)


    panels = []
    for _, r in REP.iterrows():
        eds, cov, phob = edges_for(r.c1, r.c2)
        if len(eds) + len(cov) + len(phob) >= args.network_min or cov:
            panels.append((r.c1, r.c2, r.ctg, r.area, eds, cov, phob,
                           len(eds) + len(cov) + 0.01 * len(phob)))
    panels.sort(key=lambda p: -p[7])

    # ---- protein-ligand panels: one per ligand and host environment, drawn from the copy
    # of the site with the most bonds. Residues on the left, the ligand ATOMS they touch on
    # the right, so the figure says which part of the ligand each residue holds.
    METALCOL = fs.INK
    LBOND = pd.read_csv('ligand_bonds.csv', dtype={'chain': str, 'lig_chain': str}) \
        if os.path.exists('ligand_bonds.csv') else pd.DataFrame()
    _KPRI = {'metal': 0, 'saltbridge': 1, 'hbond': 2}
    _KCOL = {'metal': 'metal', 'saltbridge': 'salt', 'hbond': 'hbond'}
    lig_panels = []
    if len(LBOND):
        LBOND['host_env'] = LBOND.lig_chain.map(env_of)
        for (code, henv), g in LBOND.groupby(['lig_resn', 'host_env'], sort=False):
            spec = g[g.kind != 'apolar']
            cnt = (spec if len(spec) else g).groupby(['lig_chain', 'lig_resi']).size()
            lch, lri = cnt.idxmax()
            gg = g[(g.lig_chain == lch) & (g.lig_resi == lri)]
            ncopy = g[['lig_chain', 'lig_resi']].drop_duplicates().shape[0]
            eds, phob = [], []
            for (ch, ri, rn, la), h in gg[gg.kind != 'apolar'].groupby(
                    ['chain', 'resi', 'resn', 'lig_atom']):
                k = min(h.kind, key=lambda x: _KPRI[x])
                eds.append(((ch, int(ri)), rn, la, '', _KCOL[k], float(h.distance.min())))
            for (ch, ri, rn), h in gg[gg.kind == 'apolar'].groupby(['chain', 'resi', 'resn']):
                if len(h) >= args.ligand_phobic_min:
                    la = h.lig_atom.value_counts().index[0]
                    phob.append(((ch, int(ri)), rn, la, '', 'phobic', len(h)))
            if eds or phob:
                lig_panels.append(('__ligand__', (code, henv, lch, int(lri), ncopy), None, None,
                                   eds, [], phob, len(eds) + 0.01 * len(phob)))
    lig_panels.sort(key=lambda p: -p[7])


    def draw_ligand_network(ax, info, eds, phob):
        code, henv, lch, lri, ncopy = info
        allm = eds + phob
        left = sorted({(e[0], e[1]) for e in allm},
                      key=lambda k: (k[0][0] != lch, k[0][0], k[0][1]))
        n = len(left)
        yl = {k: (1.0 - (i + 0.5) / max(n, 1)) for i, k in enumerate(left)}
        # ligand atoms ordered by the mean height of the residues they touch: fewer crossings
        atoms = sorted({e[2] for e in allm},
                       key=lambda a: np.mean([yl[(e[0], e[1])] for e in allm if e[2] == a]),
                       reverse=True)
        yr = {a: (1.0 - (i + 0.5) / max(len(atoms), 1)) for i, a in enumerate(atoms)}
        fsz = 6.0 if max(n, len(atoms)) <= 12 else (5.2 if max(n, len(atoms)) <= 20 else 4.4)
        xl, xr = 0.20, 0.80
        for k0, k1, la, _x, _k, nc in phob:
            ax.plot([xl, xr], [yl[(k0, k1)], yr[la]], lw=float(np.interp(nc, [3, 12], [0.5, 1.5])),
                    color=PHOBCOL, alpha=0.55, zorder=0, solid_capstyle='round')
        for k0, k1, la, _x, kind, d in eds:
            ax.plot([xl, xr], [yl[(k0, k1)], yr[la]], lw=lw_for_distance(d),
                    color=METALCOL if kind == 'metal' else fs.INTCOL.get(kind, '#999999'),
                    zorder=1, solid_capstyle='round', alpha=0.92)
        for k in left:
            ch, ri = k[0]
            ax.scatter([xl], [yl[k]], s=64, color=CHAINCOL.get(ch, ENVCOL.get(env_of.get(ch), '#999999')),
                       edgecolor='white', linewidth=0.7, zorder=3)
            lab = f'{ONE.get(k[1], k[1])}{ri}' + ('' if ch == lch else f' ({ch})')
            ax.text(xl - 0.045, yl[k], lab, fontsize=fsz, ha='right', va='center', color=fs.INK,
                    zorder=4, fontstyle='normal' if ch == lch else 'italic')
        for a in atoms:
            ax.scatter([xr], [yr[a]], s=64, color=lig_colour(code), edgecolor='white',
                       linewidth=0.7, zorder=3, marker='D' if a.upper() in
                       ('FE', 'ZN', 'MG', 'MN', 'CU', 'CO', 'NI', 'CA', 'CD', 'MO', 'W', 'V') else 'o')
            ax.text(xr + 0.045, yr[a], a, fontsize=fsz, ha='left', va='center', color=fs.INK,
                    zorder=4)
        ax.set_xlim(-0.08, 1.08); ax.set_ylim(-0.06, 1.06); ax.axis('off')
        ax.text(xl, 1.012, f'{lch}  ({ENVLAB.get(henv, henv)})', fontsize=6.0, ha='center',
                va='bottom', color=fs.INK, fontweight='bold')
        ax.text(xr, 1.012, f'{lig_label(code)} atoms', fontsize=6.0, ha='center', va='bottom',
                color=fs.INK, fontweight='bold')
        nm = sum(1 for e in eds if e[4] == 'metal')
        ns_ = sum(1 for e in eds if e[4] == 'salt')
        nh_ = sum(1 for e in eds if e[4] == 'hbond')
        parts = ([f'{nm} metal'] if nm else []) + ([f'{ns_} salt'] if ns_ else []) + \
            ([f'{nh_} H-bond{"s" if nh_ != 1 else ""}'] if nh_ else []) + \
            ([f'{len(phob)} apolar'] if phob else [])
        ax.set_title(f'{lig_label(code)} (ligand)  ·  chain {lch} {lri}'
                     + (f', 1 of {ncopy} copies' if ncopy > 1 else '')
                     + '\n' + '  ·  '.join(parts),
                     fontsize=6.5, loc='center', pad=12, color=fs.INK, linespacing=1.45)


    panels = panels + lig_panels
    if panels:
        per = max(1, args.network_per_page)
        pages = [panels[i:i + per] for i in range(0, len(panels), per)]
        for pi, page in enumerate(pages):
            ncol = min(3, len(page))
            nrow = int(np.ceil(len(page) / ncol))
            tallest = max(max(len({(e[0], e[1]) for e in p[4] + p[5] + p[6]}),
                              len({(e[2], e[3]) for e in p[4] + p[5] + p[6]})) for p in page)
            rh = min(3.4, max(1.5, 0.17 * tallest + 0.7))
            FH = rh * nrow + 1.80
            fig = plt.figure(figsize=(7.2, FH))
            gs = fig.add_gridspec(nrow, ncol, left=0.03, right=0.97,
                                  top=1 - 1.55 / FH, bottom=0.26 / FH,
                                  hspace=0.34, wspace=0.26)
            for k, p in enumerate(page):
                if p[0] == '__ligand__':
                    draw_ligand_network(fig.add_subplot(gs[k // ncol, k % ncol]), p[1], p[4], p[6])
                else:
                    draw_network(fig.add_subplot(gs[k // ncol, k % ncol]), *p[:7])
            hh = [mpl.patches.Patch(fc=fs.INTCOL[k], ec='none', label=t)
                  for k, t in [('salt', 'salt bridge'), ('hbond', 'hydrogen bond'),
                               ('stack', 'aromatic stacking'), ('catpi', 'cation–π')]
                  if any(e[4] == k for p in page for e in p[4])]
            if any(e[4] == 'metal' for p in page for e in p[4]):
                hh.insert(0, mpl.patches.Patch(fc=METALCOL, ec='none', label='metal bond'))
            if any(p[5] for p in page):
                hh.append(mpl.patches.Patch(fc=COVAL, ec='none', label='disulfide / covalent'))
            if any(p[6] for p in page):
                hh.append(mpl.patches.Patch(fc=PHOBCOL, ec='none', alpha=0.55,
                                            label='hydrophobic'))
            _lp = any(p[0] == '__ligand__' and p[6] for p in page)
            _ip = any(p[0] != '__ligand__' and p[6] for p in page)
            _pn = []
            if _ip:
                _pn.append(f'≥ {args.phobic_min} apolar atom pairs between two residues')
            if _lp:
                _pn.append(f'≥ {args.ligand_phobic_min} with a ligand (C/S within 4.0 Å)')
            fig.legend(handles=hh, frameon=False, fontsize=6.3, loc='upper center',
                       ncol=len(hh), bbox_to_anchor=(0.5, 1 - 0.40 / FH),
                       handlelength=1.1, columnspacing=1.4, handletextpad=0.4)
            # key for the line width: a tapered wedge drawn with the SAME mapping the edges
            # use, so the reader can read a bond length off the thickness of any line.
            KW, KH = 1.75, 0.30                       # inches
            axk = fig.add_axes([0.5 - KW / 2 / 7.2, 1 - 0.80 / FH, KW / 7.2, KH / FH])
            axk.set_xlim(DMIN, DMAX); axk.set_ylim(-1, 1); axk.axis('off')
            dd = np.linspace(DMIN, DMAX, 200)
            half = np.array([lw_for_distance(x) for x in dd]) / 2.0      # points
            pt2y = 2.0 / (KH * 72.0)                  # ylim span per point of height
            axk.fill_between(dd, -half * pt2y, half * pt2y, facecolor='#9A9A9A',
                             edgecolor='none', zorder=2)
            for x in (2.5, 3.0, 3.5, 4.0):
                axk.text(x, -0.95, f'{x:g}', fontsize=5.4, ha='center', va='bottom',
                         color=fs.INK, alpha=0.75)
            axk.text(DMIN - 0.06, 0, 'bond length (Å)', fontsize=5.8, ha='right',
                     va='center', color=fs.INK)
            if _pn:
                fig.text(0.5, 1 - 0.86 / FH, 'hydrophobic: ' + '; '.join(_pn), fontsize=5.2,
                         ha='center', va='top', color='#8A8A8A')
            ttl = 'Residue-level interaction networks of the symmetry-unique interfaces' + \
                (' and bound ligands' if lig_panels else '')
            if len(pages) > 1:
                ttl += f'  ({pi + 1} of {len(pages)})'
            fig.text(0.03, 1 - 0.13 / FH, ttl, fontsize=8.5, ha='left', va='top', color=fs.INK)
            save(fig, 'fig_interaction_networks' if len(pages) == 1
                 else f'fig_interaction_networks_{pi + 1}')
        print(f'  {len(panels) - len(lig_panels)} of {len(REP)} symmetry-unique interfaces drawn '
              f'(>= {args.network_min} interactions, or any covalent link)'
              + (f'; {len(lig_panels)} ligand site(s)' if lig_panels else ''), flush=True)



# ============================================================ ChimeraX colouring
with RPT.guard('ChimeraX files', ok_detail='model_interfaces.pdb + 4 .cxc scripts'):
    def write_chimerax(bsa_min):
        """Write a structure that carries the colouring, plus two small ChimeraX scripts.

      model_interfaces.pdb        OPEN THIS. B-factor = conservation grade (1-9) when a
                                  conservation file was given, otherwise buried area in
                                  A^2. Occupancy = index of the symmetry environment, so
                                  the figure palette can be reproduced from this file
                                  alone. REMARK lines carry the key and the commands.
      chimerax_colour_only.cxc    palette by symmetry environment, matching the
                                  footprint figures.
      chimerax_colour_by_interaction.cxc
                                  palette by the kind of interaction each residue makes,
                                  matching the interaction track in those figures.

    Neither script opens a structure. A .cxc that opens a file only works when that file
    sits beside it; a colour-only script works from any folder once a model is loaded,
    which is the one behaviour that never surprises anyone.
    """
        BUR = pd.read_csv('residue_burial_assembly.csv')
        sel = BUR[BUR.buried >= bsa_min]
        bur_of = {(r.chain, int(r.resi)): float(r.buried) for _, r in BUR.iterrows()}
        envs_order = sorted(set(env_of.values()))
        env_idx = {e: i + 1 for i, e in enumerate(envs_order)}
        # occupancy code: chain index with <= 8 chains (chain colours), else environment index
        _chord = [c for e_ in ENTS for c in GEO.index if prot.get(c) == e_]
        occ_idx = ({c: i + 1 for i, c in enumerate(_chord)} if CHAIN_BUDGET
                   else {c: env_idx.get(env_of.get(c), 0) for c in env_of})
        have_cons = bool(CONS)

        def ranges(nums):
            out, nums = [], sorted(int(n) for n in nums)
            for n in nums:
                if out and n == out[-1][1] + 1:
                    out[-1][1] = n
                else:
                    out.append([n, n])
            return ','.join(f'{a}-{b}' if b > a else f'{a}' for a, b in out)

        for c in model:
            gr = CONS.get(prot.get(c.id))
            for r in c:
                buried = bur_of.get((c.id, r.id[1]), 0.0)
                bval = float(gr.get(r.id[1], 0)) if gr else buried
                occ = float(occ_idx.get(c.id, 0)) if buried >= bsa_min else 0.0
                for a in r:
                    a.set_bfactor(round(bval, 2))
                    a.set_occupancy(occ)

        bcol = 'ConSurf-style conservation grade 1-9 (0 = not scored)' if have_cons \
            else 'buried surface area in A^2'
        remarks = [
            'REMARK   1 Written by 03_make_figures.py (interface analysis pipeline).',
            f'REMARK   1 B-FACTOR  = {bcol}',
            ('REMARK   1 OCCUPANCY = index of the chain, 0 if the residue' if CHAIN_BUDGET else
             'REMARK   1 OCCUPANCY = index of the symmetry environment, 0 if the residue'),
            f'REMARK   1             buries less than {bsa_min:g} A^2 against another chain.',
            'REMARK   1 This file is self-contained: open it in ChimeraX and paste',
            'REMARK   1 either command below. No other file is needed.',
            'REMARK   1',
            'REMARK   1   continuous:  color bfactor palette "#D9D9D9:#F5C26B:#B33A3A"',
            'REMARK   1   by chain:' if CHAIN_BUDGET else 'REMARK   1   by environment:',
            'REMARK   1   ' + 'color byattribute occupancy palette ' +
            '/'.join(['0,#D9D9D9'] + ([f'{occ_idx[c]},{mpl.colors.to_hex(CHAINCOL[c])}' for c in _chord]
                                      if CHAIN_BUDGET else
                                      [f'{env_idx[e]},{mpl.colors.to_hex(ENVCOL.get(e, "#999999"))}'
                                       for e in envs_order])),
            'REMARK   1',
            'REMARK   1 chain key:' if CHAIN_BUDGET else 'REMARK   1 environment key:']
        if CHAIN_BUDGET:
            for c in _chord:
                remarks.append(f'REMARK   1   {occ_idx[c]:>2}  {CHAINLAB[c]:<22} '
                               f'{mpl.colors.to_hex(CHAINCOL[c])}')
        for ent in ([] if CHAIN_BUDGET else ENTS):
            for e in sorted({x for ch, x in env_of.items() if prot[ch] == ent}):
                chs = ','.join(sorted(ch for ch in env_of if env_of[ch] == e))
                remarks.append(f'REMARK   1   {env_idx[e]:>2}  {ent:<12} {e:<8} '
                               f'{mpl.colors.to_hex(ENVCOL.get(e, "#999999"))}  chains {chs}')

        struct_name = 'model_interfaces.pdb'
        try:
            io = PDBIO(); io.set_structure(model); io.save(struct_name)
        except Exception:
            struct_name = 'model_interfaces.cif'
            io = MMCIFIO(); io.set_structure(model); io.save(struct_name)
        if struct_name.endswith('.pdb'):
            body = open(struct_name).read()
            open(struct_name, 'w').write('\n'.join(remarks) + '\n' + body)
        print(f'wrote {struct_name}  (B-factor = {bcol}; occupancy = environment index)',
              flush=True)

        # Flat lighting with silhouettes: no shading gradients to confuse with colour, and
        # a dark outline on every edge, which is what makes a figure read on paper.
        PRESET = ['hide atoms', 'show cartoons', 'color all #D9D9D9',
                  'set bgColor white', 'lighting flat', 'lighting shadows false',
                  'graphics silhouettes true width 1.5 color black',
                  # licorice: every secondary-structure element drawn as the same thin round
                  # tube, no helix cylinders, no strand arrows. Same as the menu entry
                  # Presets > Cartoons/Nucleotides > Licorice/Ovals.
                  'cartoon style protein modeHelix default arrows false xsection oval '
                  'width 1 thick 1 sides 24',
                  'cartoon style nucleic xsection oval width 4 thick 1', '']
        colour_cmds = list(PRESET)
        for c in sorted(set(BUR.chain)):
            rs = sel[sel.chain == c].resi
            if not len(rs):
                continue
            col = mpl.colors.to_hex(CHAINCOL.get(c, ENVCOL.get(env_of.get(c), '#999999')))
            # no trailing comments: ChimeraX reads a '#' mid-line as a model specifier
            colour_cmds.append(f'color /{c}:{ranges(rs)} {col}')
        # residues buried mainly by a bound ligand (a ligand belongs to its chain, so its
        # pocket is not interface burial): a light tint of the ligand's colour
        pocket = collections.defaultdict(lambda: collections.defaultdict(list))
        for k_ in list(LIGBY):
            lb = lig_buried(k_)
            code = max(lb, key=lb.get)
            if lb[code] >= bsa_min and lb[code] > bur_of.get(k_, 0.0) and k_ in bur_of:
                pocket[code][k_[0]].append(k_[1])
        for code, byc in pocket.items():
            colour_cmds.append(f'# residues buried mainly by {lig_label(code)}')
            for c, rs in sorted(byc.items()):
                colour_cmds.append(f'color /{c}:{ranges(rs)} {lig_tint(code)}')
        if CHAIN_BUDGET:
            key = ['', '# chain key, matching the budgets, contact topology and networks:']
            for c in [c for e_ in ENTS for c in GEO.index if prot.get(c) == e_]:
                key.append(f'#   {CHAINLAB[c]:<22} {mpl.colors.to_hex(CHAINCOL[c])}')
        else:
            key = ['', '# environment key, matching the footprint figures:']
            for ent in ENTS:
                for e in sorted({x for ch, x in env_of.items() if prot[ch] == ent}):
                    key.append(f'#   {ent:<12} {e:<8} '
                               f'{mpl.colors.to_hex(ENVCOL.get(e, "#999999"))}')

        head2 = [f'# Interface colouring for {os.path.basename(MODEL)}',
                 '#',
                 '# Colour commands only: this script opens nothing, so it works from any',
                 f'# folder. Open your structure first (or {struct_name}), then run this.',
                 '#',
                 f'# Residues burying at least {bsa_min:g} A^2 are coloured by symmetry',
                 '# environment, exactly as in the footprint figures; residues buried mainly',
                 '# by a bound ligand in a light tint of its colour; the rest stay grey.',
                 '']
        # bound ligands: sticks, carbon in the ligand's colour, heteroatoms by element,
        # with the name given in --ligand-names as a label
        lig_cmds = []
        for code in CFG.get('ligand_resn') or []:
            lc = LIGCOL.get(code, '#8C6239')
            lig_cmds += [f'show :{code} atoms', f'style :{code} stick',
                         f'color :{code} {lc}', f'color :{code} byhetero']
            if code in LIGNAME:
                lig_cmds.append(f'label :{code} text "{LIGNAME[code]}" height 1.2')
        if lig_cmds:
            lig_cmds = ['', '# bound ligands (sticks; heteroatoms by element)'] + lig_cmds
            key += ['# ligands:'] + [f'#   {c:<5} {LIGNAME.get(c, c):<14} '
                                     f'{LIGCOL.get(c, "#8C6239")}   pocket residues {lig_tint(c)}'
                                     for c in CFG.get('ligand_resn') or []]
        open('chimerax_colour_only.cxc', 'w').write(
            '\n'.join(head2 + colour_cmds + lig_cmds + key) + '\n')

        # ---- second script: colour by the kind of interaction a residue makes ----
        # A residue can make several kinds at once, so one colour per residue has to be a
        # choice. The most specific and most structurally constraining wins: a salt bridge
        # over cation-pi, over stacking, over a hydrogen bond, over a hydrophobic contact
        # (>= --phobic-min apolar atom contacts with one partner residue). Residues that
        # bury surface but make none of these are left in a neutral tone - the
        # "no specific contact" class.
        PRIORITY = [('covalent', 'disulfide / covalent'),
                    ('metal', 'metal coordination (ligand)'), ('salt', 'salt bridge'),
                    ('catpi', 'cation-pi'), ('stack', 'aromatic stacking'),
                    ('hbond', 'hydrogen bond'), ('phob', 'hydrophobic contact')]
        NONSPEC = '#C8C8C8'
        covres = set()
        if len(LINKS):
            _L = LINKS[(LINKS.kind.isin(['disulfide', 'isopeptide'])) & (LINKS.bonded == True)]
            for _, r in _L.iterrows():
                covres.add((r.c1, int(r.resi1))); covres.add((r.c2, int(r.resi2)))
        by_class = collections.defaultdict(lambda: collections.defaultdict(list))
        # interface residues and residues lining a bound ligand, with the contacts made with
        # either (the ligand's own contacts included)
        _keys = {(r.chain, int(r.resi)) for r in sel.itertuples()}
        _keys |= {k_ for k_ in list(LIGBY) if k_ in bur_of
                  and max(lig_buried(k_).values(), default=0.0) >= bsa_min}
        for key in sorted(_keys):
            cnt = int_counts(key)
            cls = 'covalent' if key in covres else \
                next((k for k, _ in PRIORITY[1:] if cnt and cnt.get(k)), 'none')
            by_class[cls][key[0]].append(key[1])
        # a covalently linked residue may fall below the area cut-off and still matter
        for ch, ri in covres:
            if ri not in by_class['covalent'][ch]:
                by_class['covalent'][ch].append(ri)
        icmds = list(PRESET)
        icmds[2] = 'color all #EDEDED'
        order = [k for k, _ in PRIORITY][::-1] + ['none']      # specific drawn last, on top
        for cls in order:
            if cls not in by_class:
                continue
            col = NONSPEC if cls == 'none' else (fs.COVALENT if cls == 'covalent'
                                                 else fs.INK if cls == 'metal'
                                                 else mpl.colors.to_hex(fs.INTCOL[cls]))
            lab = 'buried, no specific interaction' if cls == 'none' else \
                dict(PRIORITY)[cls]
            icmds.append(f'# {lab}')
            for c, rs in sorted(by_class[cls].items()):
                icmds.append(f'color /{c}:{ranges(rs)} {col}')
            icmds.append('')
        # Salt bridges are the one class where the chemistry is worth seeing atom by atom:
        # show the side chains and recolour the heteroatoms by element, so the charged
        # groups read directly as blue nitrogen against red oxygen. "byhetero" leaves carbon
        # at the class colour, which keeps the residue recognisable as a salt bridge.
        if 'covalent' in by_class:
            icmds.append('# disulfide / covalent side chains, by element (S yellow)')
            for c, rs in sorted(by_class['covalent'].items()):
                icmds.append(f'show /{c}:{ranges(rs)} & sidechain atoms')
                icmds.append(f'color /{c}:{ranges(rs)} & sidechain byhetero')
            icmds.append('')
        if 'salt' in by_class:
            icmds.append('# salt-bridge side chains, heteroatoms by element (N blue, O red)')
            for c, rs in sorted(by_class['salt'].items()):
                # "sidechain" includes CA; "sideonly" does not, which leaves the stick
                # floating with no bond back to the cartoon.
                icmds.append(f'show /{c}:{ranges(rs)} & sidechain atoms')
                icmds.append(f'color /{c}:{ranges(rs)} & sidechain byhetero')
            icmds.append('')
        ikey = ['# key (most specific interaction per residue wins):']
        for cls, lab in PRIORITY:
            if cls in by_class:
                n = sum(len(v) for v in by_class[cls].values())
                cc = fs.COVALENT if cls == 'covalent' else fs.INK if cls == 'metal' \
                    else mpl.colors.to_hex(fs.INTCOL[cls])
                ikey.append(f'#   {lab:<22} {cc}  {n} residues')
        if 'none' in by_class:
            n = sum(len(v) for v in by_class['none'].values())
            ikey.append(f'#   {"buried, no specific":<22} {NONSPEC}  {n} residues')
        ikey.append('#   salt-bridge side chains are shown as sticks with N blue and O red')
        ihead = [f'# Interface colouring BY INTERACTION TYPE for {os.path.basename(MODEL)}',
                 '#',
                 '# Colour commands only: open your structure first, then run this.',
                 '# Companion to the interaction track in the footprint figures, so the same',
                 '# residue carries the same colour in 2D and in 3D.',
                 '']
        open('chimerax_colour_by_interaction.cxc', 'w').write(
            '\n'.join(ihead + icmds + lig_cmds + ikey) + '\n')
        print(f'wrote chimerax_colour_only.cxc and chimerax_colour_by_interaction.cxc '
              f'({len(_keys)} residues >= {bsa_min:g} A^2 coloured, ligand pockets included)',
              flush=True)

        # ---- whole chains in the colours of the figures ----
        # by_subunit: every chain in the hex colour of its symmetry environment, the colour
        # it carries in fig_architecture, the budget panels, the footprint partner segments
        # and the network nodes. by_protein: one colour per protein, as fig_render_proteins.
        chains_all = [c.id for c in model]
        sub_cmds = list(PRESET)
        sub_key = ['', '# subunit key (chain -> environment -> colour), as in the figures:']
        if CHAIN_BUDGET:
            sub_key[1] = '# chain key (one shade per chain), as in the figures:'
            for c in [c for e_ in ENTS for c in chains_all if prot.get(c) == e_]:
                col = mpl.colors.to_hex(CHAINCOL[c])
                sub_cmds.append(f'color /{c} {col}')
                sub_key.append(f'#   {CHAINLAB[c]:<22} chain {c:<14} {col}')
        else:
            for e in ENVORD:
                chs = [c for c in chains_all if env_of.get(c) == e]
                if not chs:
                    continue
                col = mpl.colors.to_hex(ENVCOL.get(e, '#999999'))
                sub_cmds.append(f'color /{",".join(chs)} {col}')
                sub_key.append(f'#   {ENVLAB.get(e, e):<22} chains {",".join(chs):<14} {col}')
        shead = [f'# Every chain coloured by SUBUNIT (symmetry environment) for '
                 f'{os.path.basename(MODEL)}',
                 '#',
                 '# Colour commands only: open your structure first, then run this.',
                 '# Same hex colours as the contact-topology plot, the interface budgets, the',
                 '# footprint partner segments and the interaction-network nodes.', '']
        open('chimerax_colour_by_subunit.cxc', 'w').write(
            '\n'.join(shead + sub_cmds + lig_cmds + sub_key) + '\n')
        pro_cmds = list(PRESET)
        pro_key = ['', '# protein key, as in fig_render_proteins:']
        for ent in ENTS:
            chs = [c for c in chains_all if prot.get(c) == ent]
            if not chs:
                continue
            col = mpl.colors.to_hex(PAL.get(ent, '#999999'))
            pro_cmds.append(f'color /{",".join(chs)} {col}')
            pro_key.append(f'#   {ent:<22} chains {",".join(chs):<14} {col}')
        phead = [f'# Every chain coloured by PROTEIN for {os.path.basename(MODEL)}', '#',
                 '# Colour commands only: open your structure first, then run this.', '']
        open('chimerax_colour_by_protein.cxc', 'w').write(
            '\n'.join(phead + pro_cmds + lig_cmds + pro_key) + '\n')
        print('wrote chimerax_colour_by_subunit.cxc and chimerax_colour_by_protein.cxc', flush=True)


    write_chimerax(args.bsa_min)


# ============================================================ whole-model renders
# The same flat, silhouetted licorice as fig_assemblies, painted residue by residue, for
# readers who want the 3D picture without opening ChimeraX. Every figure shows the model in
# THREE views, in the symmetry frame (z = symmetry axis): from the side with the axis
# vertical, tilted (--render-view, default 62,20), and from the top, down the axis.
#   proteins      each protein in its colour; neighbouring chains alternate in shade
#   budget        the partner that buries most of each residue: each partner chain in its
#                 own shade up to 8 chains, else by symmetry environment; for a pocket residue the bound ligand (a
#                 light tint of its colour); grey where the residue is not at an interface
#   interactions  the most specific contact each residue makes, in the same priority as
#                 chimerax_colour_by_interaction.cxc: covalent > salt bridge > cation-pi >
#                 stacking > hydrogen bond > hydrophobic; buried without any of these in a
#                 mid grey, not at an interface in a light grey
# All use the --bsa-min cut-off of the ChimeraX scripts, so 2D, ChimeraX and the renders
# agree residue for residue.
if not args.render:
    RPT.skip('whole-model renders', 'not requested (--no-render)')
else:
  with RPT.guard('whole-model renders', ok_detail='fig_render_proteins, fig_render_budget, '
                                                  'fig_render_interactions (3 views each)'):
    from render_assembly import licorice
    try:
        _el, _az = (float(x) for x in args.render_view.split(','))
    except Exception:
        _el, _az = 62.0, 20.0
        RPT.default('render view', f'could not read --render-view {args.render_view!r}; '
                                   'used 62,20')
    # model -> symmetry frame (rows of frame_rotation are the frame axes; z = the axis)
    try:
        _FR = np.asarray(CFG['frame_rotation'], float)
        _FO = np.asarray(CFG['frame_origin'], float)
        assert _FR.shape == (3, 3) and _FO.shape == (3,)
    except Exception:
        _FR, _FO = np.eye(3), None
    _BUR = pd.read_csv('residue_burial_assembly.csv')
    _bur = {(r.chain, int(r.resi)): float(r.buried) for r in _BUR.itertuples()}
    # area each residue loses to each partner PROTEIN, summed over the partner chains
    # (by partner SUBUNIT in shades of the molecule colour, as in the budget figures)
    # up to 8 chains: every partner CHAIN in its own shade of its molecule's colour, so the
    # render says which subunit buries a surface (alpha1 vs alpha2, protease A vs B); more
    # chains: by symmetry environment (or by molecule with --partner-colours molecule)
    _chs = [c for c in GEO.index if c in prot]
    if CHAIN_BUDGET:
        RKEYS = [c for e_ in ENTS for c in _chs if prot[c] == e_]
        RCOL = {c: CHAINCOL[c] for c in RKEYS}
        RLAB = {c: CHAINLAB[c] for c in RKEYS}
        _pk = lambda c: c
    else:
        _pk = (lambda c: env_of[c]) if SUB_BUDGET else (lambda c: prot[c])
        RKEYS, RCOL, RLAB = (ENVORD, ENVCOL, ENVLAB) if SUB_BUDGET else (ENTS, PAL, {e: e for e in ENTS})
    _by = collections.defaultdict(lambda: collections.defaultdict(float))
    for r in RES_ALL.itertuples():
        partner = r.c2 if r.chain == r.c1 else r.c1
        if partner in prot:
            _by[(r.chain, int(r.resi))][_pk(partner)] += float(r.dsasa)
    _cov = set()
    if len(LINKS):
        _Lk = LINKS[(LINKS.kind.isin(['disulfide', 'isopeptide'])) & (LINKS.bonded == True)]
        for r in _Lk.itertuples():
            _cov.add((r.c1, int(r.resi1))); _cov.add((r.c2, int(r.resi2)))
            # a bonded residue counts as buried by the protein it is bonded to, even if it
            # buries little surface, so both renders mark the same residues
            if r.c2 in prot:
                _by[(r.c1, int(r.resi1))][_pk(r.c2)] += 0.0
            if r.c1 in prot:
                _by[(r.c2, int(r.resi2))][_pk(r.c1)] += 0.0
    G_OUT, G_NONSPEC = '#E3E3E3', '#BDBDBD'
    _KIND_ORDER = ('metal', 'salt', 'catpi', 'stack', 'hbond', 'phob')
    ICOL = {'covalent': fs.COVALENT, 'none': G_NONSPEC, 'metal': fs.INK}
    ICOL.update({k: mpl.colors.to_hex(fs.INTCOL[k]) for k in _KIND_ORDER if k != 'metal'})
    ILAB = {'covalent': 'disulfide / covalent', 'metal': 'metal coordination (ligand)',
            'salt': 'salt bridge', 'catpi': 'cation–π',
            'stack': 'aromatic stacking', 'hbond': 'hydrogen bond',
            'phob': 'hydrophobic contact', 'none': 'buried, no specific contact'}
    _CA, _cb, _ci, _rows = {}, {}, {}, []
    _nb, _ni = collections.Counter(), collections.Counter()
    for ch in model:
        cb, ci, pts = [], [], []
        for res in ch:
            # trace atom: CA for amino acids, C4' for nucleotides (DNA / RNA)
            _ta = 'CA' if 'CA' in res else ("C4'" if "C4'" in res else None)
            if _ta is None:
                continue
            key = (ch.id, res.id[1]); pts.append(res[_ta].coord)
            _lb = lig_buried(key)                    # area lost to bound ligands, by code
            at_if = (_bur.get(key, 0.0) >= args.bsa_min or key in _cov
                     or max(_lb.values(), default=0.0) >= args.bsa_min)
            _all = dict(_by.get(key, {}))
            _all.update({('lig', c_): a_ for c_, a_ in _lb.items()})
            part = max(_all, key=_all.get) if (at_if and _all) else None
            if key in _cov:
                cls = 'covalent'
            elif at_if:
                cnt = int_counts(key)
                cls = next((k for k in _KIND_ORDER if cnt and cnt.get(k)), 'none')
            else:
                cls = None
            if part is None and at_if:
                part = '_multi'      # buried only when several chains are present together
            cb.append(RCOL[part] if part in RCOL else lig_tint(part[1]) if isinstance(part, tuple)
                      else (G_NONSPEC if part == '_multi' else G_OUT))
            ci.append(ICOL[cls] if cls else G_OUT)
            _nb[part] += 1; _ni[cls] += 1
            _rows.append((ch.id, res.id[1], prot.get(ch.id, ''),
                          f'{lig_label(part[1])} (ligand)' if isinstance(part, tuple) else
                          {None: '', '_multi': 'several chains together'}.get(part, RLAB.get(part, part)),
                          cls or ''))
        if len(pts) >= 4:
            P_ = np.asarray(pts, float)
            if _FO is not None:
                P_ = (P_ - _FO) @ _FR.T
            _CA[ch.id] = P_; _cb[ch.id] = cb; _ci[ch.id] = ci
    pd.DataFrame(_rows, columns=['chain', 'resi', 'protein', 'buried_mainly_by',
                                 'interaction_class']).to_csv('render_residue_colours.csv',
                                                              index=False)

    # proteins: one colour per protein, neighbouring chains in three alternating shades so
    # the subunits can be told apart (ordered by height along the axis, then by angle)
    _cp = {}
    for e in ENTS:
        chs = [c for c in _CA if prot.get(c) == e]
        ctr = {c: _CA[c].mean(axis=0) for c in chs}
        zs = np.array([ctr[c][2] for c in chs]) if chs else np.array([])
        zstep = max(float(np.ptp(zs)) / 8.0, 4.0) if len(zs) else 1.0
        chs.sort(key=lambda c: (round(ctr[c][2] / zstep), np.arctan2(ctr[c][1], ctr[c][0])))
        base = mpl.colors.to_rgb(PAL[e])
        tones = [base, tuple(0.62 * np.array(base) + 0.38), tuple(0.72 * np.array(base))]
        for k, c in enumerate(chs):
            _cp[c] = mpl.colors.to_hex(tones[k % 3]) if len(chs) > 1 else PAL[e]

    VIEWS = [(0.0, _az, 'side · axis vertical'), (_el, _az, f'tilted · {_el:g}°'),
             (90.0, _az, 'top · down the axis')]

    # bound ligands as balls in their colour, in the symmetry frame like the chains
    _SPH = []
    for _nm, _xyz in LIGXYZ.items():
        Q_ = np.asarray(_xyz, float)
        if _FO is not None and len(Q_):
            Q_ = (Q_ - _FO) @ _FR.T
        if len(Q_):
            _SPH.append((Q_, lig_colour(_nm), 1.15))
    _HLIG = [mpl.patches.Patch(fc=lig_colour(n_), ec='#1E1E1E', lw=0.3,
                               label=f'{lig_label(n_)} (ligand)') for n_ in LIGXYZ]

    def _render(cols, title, handles, fname, ncol=3, note=None):
        handles = list(handles) + _HLIG
        W_, PW = 7.2, 2.3                                # inches: figure, one panel
        nrow_leg = int(np.ceil(len(handles) / ncol))
        FH = 0.42 + PW + 0.22 + 0.15 * nrow_leg + 0.12
        fig = plt.figure(figsize=(W_, FH))
        gap = (W_ - 3 * PW) / 4
        for k, (el, az, lab) in enumerate(VIEWS):
            ax = fig.add_axes([(gap + k * (PW + gap)) / W_, (FH - 0.42 - PW) / FH,
                               PW / W_, PW / FH])
            licorice(ax, _CA, cols, elev=el, azim=az, dpi=600, spheres=_SPH)
            fig.text((gap + k * (PW + gap) + PW / 2) / W_, (FH - 0.40) / FH, lab,
                     ha='center', va='bottom', fontsize=5.6, color='#555555')
        fig.text(0.5, 1 - 0.05 / FH, f'{len(_CA)} chain{"s" if len(_CA) != 1 else ""} · whole model · {title}',
                 ha='center', va='top', fontsize=6.8, color='#333333')
        ytop = (FH - 0.42 - PW - 0.06) / FH
        if note is None:
            note = f'residues burying ≥ {args.bsa_min:g} Å$^2$ coloured' + _AXNOTE
        fig.text(0.5, ytop, note, ha='center', va='top', fontsize=4.8, color='#8A8A8A')
        fig.legend(handles=handles, frameon=False, fontsize=5.4, loc='upper center',
                   ncol=ncol, bbox_to_anchor=(0.5, ytop - 0.14 / FH), handlelength=1.0,
                   handletextpad=0.4, columnspacing=1.6, labelspacing=0.35)
        fig.savefig(fname + '.png', dpi=600); fig.savefig(fname + '.pdf'); plt.close(fig)
        print('wrote', fname, flush=True)

    _hp = [mpl.patches.Patch(fc=PAL[e], ec='#1E1E1E', lw=0.3,
                             label=(lambda n_: f'{e}  ({n_} chain{"s" if n_ != 1 else ""})')(sum(1 for c in _CA if prot.get(c) == e)))
           for e in ENTS if any(prot.get(c) == e for c in _CA)]
    _render(_cp, 'coloured by molecule (shades = individual chains)', _hp,
            'fig_render_proteins', note=_AXNOTE.lstrip(' ·'))
    _hb = [mpl.patches.Patch(fc=RCOL[e], ec='#1E1E1E', lw=0.3,
                             label=f'buried mainly by {RLAB[e]}  ({_nb[e]:,})')
           for e in RKEYS if _nb[e]]
    _hb += [mpl.patches.Patch(fc=lig_tint(p_[1]), ec='#1E1E1E', lw=0.3,
                              label=f'buried mainly by {lig_label(p_[1])}  ({_nb[p_]:,})')
            for p_ in sorted(k_ for k_ in _nb if isinstance(k_, tuple))]
    if _nb['_multi']:
        _hb.append(mpl.patches.Patch(fc=G_NONSPEC, ec='#1E1E1E', lw=0.3,
                                     label=f'buried only by several chains together  '
                                           f'({_nb["_multi"]:,})'))
    _hb.append(mpl.patches.Patch(fc=G_OUT, ec='#1E1E1E', lw=0.3,
                                 label=f'not at an interface  ({_nb[None]:,})'))
    _render(_cb, 'coloured by burying partner (interface budget)', _hb, 'fig_render_budget')
    _hi = [mpl.patches.Patch(fc=ICOL[k], ec='#1E1E1E', lw=0.3,
                             label=f'{ILAB[k]}  ({_ni[k]:,})')
           for k in ('covalent',) + _KIND_ORDER + ('none',) if _ni[k]]
    _hi.append(mpl.patches.Patch(fc=G_OUT, ec='#1E1E1E', lw=0.3,
                                 label=f'not at an interface  ({_ni[None]:,})'))
    _ttl = 'coloured by interaction type'
    if LOWCONF:
        _ttl += f'  ({LOWTXT})'
    _render(_ci, _ttl, _hi, 'fig_render_interactions', ncol=4)

RPT.done()
