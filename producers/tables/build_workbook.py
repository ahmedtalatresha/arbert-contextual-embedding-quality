#!/usr/bin/env python3
"""Collect the manuscript tables into one workbook.

Usage: python3 producers/tables/build_workbook.py [OUT_XLSX]

Every sheet is one paper table, read from the committed CSV that produces it, so the workbook never
carries a number of its own. Sheet order follows the manuscript: Table 8 is the compute accounting and
Tables 9 to 20 are the result tables.
"""
import csv
import os
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
T = os.path.join(ROOT, 'results', 'tables')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(T, 'manuscript_tables.xlsx')

SHEETS = [
    ('Table08_Compute', os.path.join(T, 'table08_compute_totals.csv')),
    ('Table09_TFIDF', os.path.join(T, 'table09_tfidf_sixteen.csv')),
    ('Table10_Frozen', os.path.join(T, 'table10_frozen_sixteen.csv')),
    ('Table11_Finetuned', os.path.join(T, 'table11_finetuned_sixteen.csv')),
    ('Table12_AraBERTv2', os.path.join(ROOT, 'arabert-v2-arm', 'table12_frozen_arabertv02_sixteen.csv')),
    ('Table13_KNNReference', os.path.join(T, 'table13_knn_euclidean_reference.csv')),
    ('Table14_Summary', os.path.join(T, 'table14_representation_summary.csv')),
    ('Table15_Classical', os.path.join(T, 'table15_accuracy_across_representations.csv')),
    ('Table16_PairedGain', os.path.join(T, 'table16_frozen_vs_finetuned.csv')),
    ('Table17_AccMacroF1', os.path.join(T, 'table17_accuracy_macro_f1.csv')),
    ('Table18_PerClass', os.path.join(T, 'table18_per_class.csv')),
    ('Table19_McNemar', os.path.join(T, 'table19_mcnemar_svm_fixed.csv')),
    ('Table20_Ablation', os.path.join(T, 'table20_ablation_matrix.csv')),
]


def main():
    wb = Workbook()
    wb.remove(wb.active)
    for name, path in SHEETS:
        rows = list(csv.reader(open(path, newline='')))
        ws = wb.create_sheet(name[:31])
        for r in rows:
            ws.append(r)
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.alignment = Alignment(vertical='center', wrap_text=True)
        widths = {}
        for row in ws.iter_rows(values_only=True):
            for i, v in enumerate(row, start=1):
                widths[i] = max(widths.get(i, 8), min(48, len(str(v or '')) + 2))
        for i, w in widths.items():
            ws.column_dimensions[get_column_letter(i)].width = w
        ws.freeze_panes = 'A2'
        ws.auto_filter.ref = ws.dimensions
    wb.save(OUT)
    print('wrote %s with %d sheets' % (OUT, len(SHEETS)))
    for name, path in SHEETS:
        print('  %-22s %s' % (name, os.path.relpath(path, ROOT)))


if __name__ == '__main__':
    main()
