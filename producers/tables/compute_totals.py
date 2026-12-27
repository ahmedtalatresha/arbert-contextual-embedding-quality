#!/usr/bin/env python3
"""Build paper Table 8, the compute accounting, from the run log.

Usage: python3 producers/tables/compute_totals.py [ACCOUNTING_CSV] [OUT_CSV]

The accounting file (committed as results/compute_accounting.csv) has one row per Kaggle run or
sandbox stage with the columns stage, category, notebook_or_run, version, version_message, status,
device, seconds, hours, basis.

What counts, and why:

- only rows whose status is success, measured or estimated: a failed run or a run that never started
  does not describe work the paper used;
- the SANAD external check is counted from the run the paper reports, version 5 of the McNemar
  notebook (8,823.7 s, 2.451 h, the Kaggle banner time like every other row here); every run of the
  earlier notebook repeated the same check and is dropped below, so the experiment is never billed
  twice;
- a device that names a GPU counts as GPU time and everything else as CPU time, with no multiplier
  for a two-card session: the notebooks that ran on a T4 x2 session used one card (the loops are not
  data-parallel), so the wall clock is the machine time they occupied.

The two totals are printed and written to the output CSV with the per-stage rows above them.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'results', 'compute_accounting.csv')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'results', 'tables', 'table08_compute_totals.csv')

COUNTED = ('success', 'measured', 'estimated')
# the SANAD external check ran on two notebooks; only the later one is the source of the paper's
# numbers, so every run of the earlier notebook is superseded whatever its version
SUPERSEDED_RUNS = ('evaluation-external-sanad-check',)


def is_gpu(device):
    return 'GPU' in device.upper()


def dropped(row):
    return row['notebook_or_run'] in SUPERSEDED_RUNS


def main():
    rows = list(csv.DictReader(open(SRC, newline='')))
    counted = [r for r in rows if r['status'] in COUNTED and not dropped(r)]
    skipped_status = [r for r in rows if r['status'] not in COUNTED]
    skipped_dropped = [r for r in rows if r['status'] in COUNTED and dropped(r)]

    gpu = sum(float(r['hours'] or 0) for r in counted if is_gpu(r['device']))
    cpu = sum(float(r['hours'] or 0) for r in counted if not is_gpu(r['device']))

    # per-stage rows: one line per stage and device class, so Table 8 can show where the time went
    by_stage = {}
    for r in counted:
        key = (r['stage'], 'GPU' if is_gpu(r['device']) else 'CPU')
        hours, runs, devices = by_stage.get(key, (0.0, 0, set()))
        by_stage[key] = (hours + float(r['hours'] or 0), runs + 1, devices | {r['device']})

    out = [['Stage', 'Device', 'Hardware', 'Runs', 'Hours']]
    for (stage, dev), (hours, runs, devices) in sorted(by_stage.items(), key=lambda kv: (-kv[1][0], kv[0])):
        out.append([stage, dev, '; '.join(sorted(devices)), str(runs), '%.3f' % hours])
    out.append(['Total GPU', 'GPU', '', '', '%.2f' % gpu])
    out.append(['Total CPU', 'CPU', '', '', '%.2f' % cpu])

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', newline='') as fh:
        csv.writer(fh).writerows(out)

    print('accounting rows        %d' % len(rows))
    print('counted                %d' % len(counted))
    print('skipped, status        %d' % len(skipped_status))
    print('skipped, superseded    %d  %s' % (len(skipped_dropped),
                                             ['%s v%s (%.3f h)' % (r['stage'], r['version'], float(r['hours'] or 0))
                                              for r in skipped_dropped]))
    print('GPU-hours              %.3f  -> %.2f' % (gpu, gpu))
    print('CPU-hours              %.3f  -> %.2f' % (cpu, cpu))
    print('wrote %s' % OUT)


if __name__ == '__main__':
    main()
