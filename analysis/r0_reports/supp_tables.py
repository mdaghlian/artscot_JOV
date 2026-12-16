"""Supplementary tables for the paper, built from the outputs of artscot_plots.ipynb.

Table S1 (compact, for the PDF): per ROI and scotoma size, the number of participants
    with a significant within-participant SCPC test (1G-pRF vs DN-pRF shift magnitude),
    out of those tested, at l0 = 5 mm (main), 3.5 and 10 mm (sensitivity), uncorrected
    and Bonferroni-corrected across ROIs within participant.
Data S1 (full, supplementary data file): one row per participant x scotoma x ROI with
    vertex count, mean shifts, difference, 95% CI (5 mm) and all p-values.
Table S2: group-level paired t-tests across participants (FDR across ROIs).

Inputs : prf_for_pub/group_stats/within_subject_stats_{AS1,AS2}.csv, group_stats_{AS1,AS2}.csv
Outputs: prf_for_pub/supp_tables/
    table_S1_within_participant_summary.{csv,md,xlsx}
    data_S1_within_participant_full.{csv,xlsx}
    table_S2_group.{csv,md,xlsx}

Usage (artscot env): cd analysis/r0_reports && python supp_tables.py
"""
import os
import pandas as pd

from artscot_JOV.load_saved_info import default_prf_dir

opj = os.path.join
src = opj(default_prf_dir, 'group_stats')
out_dir = opj(default_prf_dir, 'supp_tables')
os.makedirs(out_dir, exist_ok=True)

ALPHA = 0.05
TASKS = {'AS1': 'Small scotoma', 'AS2': 'Large scotoma'}
ROI_ORDER = ['v1', 'v2', 'v3', 'v3ab', 'v4', 'LO', 'TO', 'IPS']
ROI_NAME = {'v1': 'V1', 'v2': 'V2', 'v3': 'V3', 'v3ab': 'V3AB', 'v4': 'hV4',
            'LO': 'LO', 'TO': 'TO', 'IPS': 'IPS'}


def md_table(df):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(map(str, cols)) + ' |',
             '| ' + ' | '.join('---' for _ in cols) + ' |']
    lines += ['| ' + ' | '.join(map(str, r)) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join(lines)


ws = pd.concat([pd.read_csv(opj(src, f'within_subject_stats_{t}.csv')).assign(task=t)
                for t in TASKS], ignore_index=True)

# ---- Table S1: counts per ROI x scotoma x length, split into two panels -------------
# Panel A: uncorrected; panel B: Bonferroni across ROIs within participant x scotoma.
# Cells: number of participants with p < ALPHA; 'n' = participants tested.
LEN_HEAD = {'5mm': '5 mm (main)', '3p5mm': '3.5 mm', '10mm': '10 mm'}
SHORT = {'AS1': 'Small', 'AS2': 'Large'}


def s1_panel(pcol):
    rows = []
    for roi in ROI_ORDER + ['All']:
        row = {'ROI': ROI_NAME.get(roi, 'All')}
        for t in TASKS:
            d = ws[ws.task == t] if roi == 'All' else ws[(ws.task == t) & (ws.roi == roi)]
            row[f'{SHORT[t]}: n'] = len(d)
            for L, head in LEN_HEAD.items():
                row[f'{SHORT[t]}: {head}'] = int((d[pcol.format(L=L)] < ALPHA).sum())
        rows.append(row)
    return pd.DataFrame(rows)


panel_a, panel_b = s1_panel('p_{L}'), s1_panel('p_bonf_{L}')
pd.concat([panel_a.assign(correction='uncorrected'), panel_b.assign(correction='Bonferroni')]
          ).to_csv(opj(out_dir, 'table_S1_within_participant_summary.csv'), index=False)
n_neg = int(((ws.p_5mm < ALPHA) & (ws.mean_diff < 0)).sum())
caption_s1 = (
    '**Table S1.** Number of participants with a significant within-participant difference in '
    'shift magnitude (1G-pRF minus DN-pRF; SCPC on Euclidean pial coordinates, '
    f'p < {ALPHA}), per ROI and scotoma size. **A:** uncorrected. **B:** Bonferroni-corrected '
    'across ROIs within each participant and scotoma size. Columns give the assumed worst-case '
    'correlation length ℓ₀: 5 mm is the main analysis, 3.5 and 10 mm are sensitivity analyses. '
    '*n* = number of participants tested (ROIs with fewer than 50 vertices were excluded); in the All row, counts are participant × ROI tests. '
    f'Significant differences in the opposite direction (DN-pRF > 1G-pRF) at 5 mm: {n_neg}. '
    'Per-participant values are given in Data S1.')
s1_md = (caption_s1 + '\n\n**A. Uncorrected**\n\n' + md_table(panel_a)
         + '\n\n**B. Bonferroni-corrected within participant**\n\n' + md_table(panel_b) + '\n')
open(opj(out_dir, 'table_S1_within_participant_summary.md'), 'w').write(s1_md)

# ---- Data S1: full per-participant table --------------------------------------------
full = ws.assign(scotoma=ws.task.map(TASKS), ROI=ws.roi.map(ROI_NAME),
                 roi_order=ws.roi.map({r: i for i, r in enumerate(ROI_ORDER)}))
full = full.sort_values(['task', 'sub', 'roi_order'])
full = full.rename(columns={
    'sub': 'participant', 'n_vx': 'n_vertices',
    'mean_gauss': 'mean_shift_1G_deg', 'mean_norm': 'mean_shift_DN_deg',
    'mean_diff': 'diff_1G_minus_DN_deg', 'ci_lo_5mm': 'ci95_lo_5mm_deg', 'ci_hi_5mm': 'ci95_hi_5mm_deg',
    'p_5mm': 'p_5mm', 'p_bonf_5mm': 'p_bonf_5mm', 'p_3p5mm': 'p_3.5mm',
    'p_bonf_3p5mm': 'p_bonf_3.5mm', 'p_10mm': 'p_10mm', 'p_bonf_10mm': 'p_bonf_10mm'})
cols = ['scotoma', 'participant', 'ROI', 'n_vertices', 'mean_shift_1G_deg', 'mean_shift_DN_deg',
        'diff_1G_minus_DN_deg', 'ci95_lo_5mm_deg', 'ci95_hi_5mm_deg', 'p_5mm', 'p_bonf_5mm',
        'p_3.5mm', 'p_bonf_3.5mm', 'p_10mm', 'p_bonf_10mm']
full[cols].round(4).to_csv(opj(out_dir, 'data_S1_within_participant_full.csv'), index=False)

# ---- Table S2: group tests, one row per ROI, scotoma sizes side by side --------------
def fmt_p(p):
    return '< 0.001' if p < 0.001 else f'{p:.3f}'


grp = {t: pd.read_csv(opj(src, f'group_stats_{t}.csv')).set_index('roi') for t in TASKS}
s2_rows, s2_sig = [], []          # s2_sig: (row, column name) of FDR-significant cells
for roi in ROI_ORDER:
    row = {'ROI': ROI_NAME[roi]}
    for t in TASKS:
        r = grp[t].loc[roi]
        k = SHORT[t]
        row[f'{k}: n'] = int(r.n_sub)
        row[f'{k}: Δ (°)'] = round(float(r.mean_diff), 3)
        row[f'{k}: t (df)'] = f'{r.t_statistic:.2f} ({int(r.n_sub) - 1})'
        row[f'{k}: p'] = fmt_p(r.p_value)
        row[f'{k}: p (FDR)'] = fmt_p(r.p_corrected)
        if r.significant:
            s2_sig.append((len(s2_rows), f'{k}: p (FDR)'))
    s2_rows.append(row)
s2 = pd.DataFrame(s2_rows)
s2.to_csv(opj(out_dir, 'table_S2_group.csv'), index=False)
caption_s2 = (
    '**Table S2.** Group-level comparison of shift magnitude between the 1G-pRF and DN-pRF '
    'models. For each ROI and scotoma size, the per-participant mean shift magnitudes were '
    'compared with a paired t-test across participants. Δ = mean across participants of '
    '(1G-pRF minus DN-pRF) shift magnitude, in degrees. p (FDR) = Benjamini–Hochberg '
    f'corrected across ROIs within each scotoma size; values in bold are significant (α = {ALPHA}). '
    'n = number of participants.')
s2_md_df = s2.copy()
for ri, col in s2_sig:
    s2_md_df.loc[ri, col] = f'**{s2_md_df.loc[ri, col]}**'
s2_md = caption_s2 + '\n\n' + md_table(s2_md_df) + '\n'
open(opj(out_dir, 'table_S2_group.md'), 'w').write(s2_md)


# ---- Excel versions ---------------------------------------------------------------
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

THIN = Side(style='thin', color='999999')
HEAD_FILL = PatternFill('solid', fgColor='E8ECF1')
MAIN_FILL = PatternFill('solid', fgColor='F5F7FA')


def _strip_md(txt):
    return txt.replace('**', '').replace('*', '')


def write_grouped(sheet, start_row, title, df, bold_cells=(), shade_cols=()):
    """Write df with a two-level header ('Small: x' -> group 'Small scotoma', sub 'x').
    Returns the next free row."""
    sheet.cell(start_row, 1, title).font = Font(bold=True, size=11)
    r_grp, r_sub = start_row + 1, start_row + 2
    groups = {}
    for ci, col in enumerate(df.columns, start=1):
        if ': ' in col:
            g, sub = col.split(': ', 1)
            groups.setdefault(g, []).append(ci)
        else:
            sub = col
            sheet.merge_cells(start_row=r_grp, start_column=ci, end_row=r_sub, end_column=ci)
        c = sheet.cell(r_sub if ': ' in col else r_grp, ci, sub)
        c.font, c.fill = Font(bold=True), HEAD_FILL
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    for g, cols in groups.items():
        sheet.merge_cells(start_row=r_grp, start_column=cols[0], end_row=r_grp, end_column=cols[-1])
        c = sheet.cell(r_grp, cols[0], f'{g} scotoma')
        c.font, c.fill = Font(bold=True), HEAD_FILL
        c.alignment = Alignment(horizontal='center')
    for rr in (r_grp, r_sub):
        for ci in range(1, len(df.columns) + 1):
            sheet.cell(rr, ci).fill = HEAD_FILL
            sheet.cell(rr, ci).border = Border(top=THIN if rr == r_grp else None, bottom=THIN)
    bold_cells = set(bold_cells)
    for ri, row in enumerate(df.itertuples(index=False)):
        rr = r_sub + 1 + ri
        is_total = str(row[0]) == 'All'
        for ci, (col, val) in enumerate(zip(df.columns, row), start=1):
            c = sheet.cell(rr, ci, val)
            c.alignment = Alignment(horizontal='left' if ci == 1 else 'center')
            if col in shade_cols:
                c.fill = MAIN_FILL
            if (ri, col) in bold_cells or is_total:
                c.font = Font(bold=True)
            if is_total:
                c.border = Border(top=THIN)
            if isinstance(val, float):
                c.number_format = '0.000'
    last = r_sub + len(df)
    for ci in range(1, len(df.columns) + 1):
        sheet.cell(last, ci).border = Border(bottom=THIN, top=sheet.cell(last, ci).border.top)
    return last + 2


def caption_row(sheet, row, text, ncols):
    sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=ncols)
    c = sheet.cell(row, 1, _strip_md(text))
    c.alignment = Alignment(wrap_text=True, vertical='top')
    sheet.row_dimensions[row].height = 15 * (len(text) // (ncols * 11) + 2)


def widths(sheet, ncols, first=12, rest=11):
    sheet.column_dimensions['A'].width = first
    for ci in range(2, ncols + 1):
        sheet.column_dimensions[get_column_letter(ci)].width = rest


# Table S1
wb = Workbook()
ws1 = wb.active
ws1.title = 'Table S1'
nc = len(panel_a.columns)
caption_row(ws1, 1, caption_s1, nc)
main_cols = [c for c in panel_a.columns if '(main)' in c]
nxt = write_grouped(ws1, 3, 'A. Uncorrected', panel_a, shade_cols=main_cols)
write_grouped(ws1, nxt, 'B. Bonferroni-corrected within participant', panel_b, shade_cols=main_cols)
widths(ws1, nc)
wb.save(opj(out_dir, 'table_S1_within_participant_summary.xlsx'))

# Table S2
wb = Workbook()
ws2 = wb.active
ws2.title = 'Table S2'
nc = len(s2.columns)
caption_row(ws2, 1, caption_s2, nc)
write_grouped(ws2, 3, 'Paired t-tests across participants', s2, bold_cells=s2_sig)
widths(ws2, nc, rest=10)
wb.save(opj(out_dir, 'table_S2_group.xlsx'))

# Data S1 (full table, one sheet, frozen header)
data_s1 = full[cols].round(4)
with pd.ExcelWriter(opj(out_dir, 'data_S1_within_participant_full.xlsx'), engine='openpyxl') as xw:
    data_s1.to_excel(xw, sheet_name='Data S1', index=False)
    sheet = xw.sheets['Data S1']
    sheet.freeze_panes = 'D2'
    for ci, col in enumerate(data_s1.columns, start=1):
        c = sheet.cell(1, ci)
        c.font, c.fill = Font(bold=True), HEAD_FILL
        c.alignment = Alignment(wrap_text=True, horizontal='center')
        sheet.column_dimensions[get_column_letter(ci)].width = max(11, min(len(col) + 2, 22))
    sheet.auto_filter.ref = sheet.dimensions

print(s1_md)
print(f'Data S1: {len(full)} rows -> data_S1_within_participant_full.{{csv,xlsx}}')
print(s2_md)
