#!/usr/bin/env python3
"""Build Tables 8-10 and 13-17 of the paper from the committed results files. Table 12 is documented separately as partial, and Table 18 is the committed McNemar CSV.

Inputs (all in results/ or results/tables/ of the repository):
  all_results_full_corpus.csv     48 rows: 16 classifiers x 3 ARBERT representations
  word2vec_table.csv              18 rows x 2 Word2Vec representations
  bootstrap_available_configs.csv the variant rows needed for the better-variant column
  ../../arabert-v2-arm/table_frozen_arabertv02_sixteen.csv 16 AraBERT v2 rows for Table 13
  fit_{tfidf,frozen,finetuned}.npz  stored per-document predictions for Table 17

Outputs go to the directory given as argv[1] (default: ./out).
"""
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)

ARMS = ('tfidf', 'frozen', 'finetuned')
ARMNAME = {'tfidf': 'TF-IDF', 'frozen': 'Frozen ARBERT', 'finetuned': 'Fine-tuned ARBERT'}
PRETTY = {'LGBM': 'LightGBM', 'XGB': 'XGBoost'}
# the order the paper prints the sixteen classifiers in
ORDER = ['LSTM', 'BiLSTM', 'GRU', 'BiGRU', 'CNN', 'MLP', 'Transformer',
         'SVM', 'LightGBM', 'HistGradientBoosting', 'XGBoost', 'ExtraTrees',
         'RandomForest', 'KNN', 'ElasticNet', 'DecisionTree']
# Ties: the manuscript prints the frozen table's BiLSTM before its GRU at 0.9618, so that one table
# resolves equal accuracies by ORDER. The other two tables keep the row order they already print.
TIE_ORDER = {'frozen': {name: i for i, name in enumerate(ORDER)}}


def read_csv(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def famkey(name):
    return (name.replace('_cosine_l2', '').replace('_logistic', '')
                .replace('_euclidean_standardised', '').replace('_regression_rounded', ''))


def pretty(name):
    return PRETTY.get(name, name)


def load_all():
    rows = read_csv(os.path.join(HERE, '..', '..', 'results', 'all_results_full_corpus.csv'))
    for r in rows:
        r['accuracy'] = float(r['accuracy'])
        r['macro_f1'] = float(r['macro_f1'])
    # The published sixteen-row TF-IDF and frozen banks use the logistic ElasticNet
    # variant where it was computed; all_results_full_corpus.csv retains the older
    # regression rows for those two arms. Replace only those two cells from the
    # committed metric file. Fine-tuned ElasticNet remains the three-seed regression.
    metric_path = os.path.join(HERE, '..', '..', 'results', 'metrics_classical_full.csv')
    metrics = {r['key']: r for r in read_csv(metric_path)}
    variant_keys = {'tfidf': 'tfidf|ElasticNet_logistic',
                    'frozen': 'frozen|masked|ElasticNet_logistic'}
    for r in rows:
        if r['classifier'] == 'ElasticNet' and r['representation'] in variant_keys:
            m = metrics[variant_keys[r['representation']]]
            r['accuracy'] = float(m['acc'])
            r['macro_f1'] = float(m['macro_f1'])
    return rows


def load_variants():
    """Family-maximum accuracy per arm, using the variant rows where they exist."""
    rows = read_csv(os.path.join(HERE, 'bootstrap_available_configs.csv'))
    best = {}
    for r in rows:
        arm = r['key'].split('|')[0]
        clf = r['key'].split('|')[1] if arm == 'finetuned' else r['key'].split('|')[-1]
        fam = (clf.replace('_cosine_l2', '').replace('_logistic', '')
                  .replace('_euclidean_standardised', '').replace('_regression_rounded', ''))
        best.setdefault((arm, fam), []).append(float(r['accuracy']))
    return {k: max(v) for k, v in best.items()}


# ---------------------------------------------------------------- Tables 8, 9, 10
def table_by_arm(rows, arm):
    by = {pretty(r['classifier']): r for r in rows if r['representation'] == arm}
    out = [['Model', 'Accuracy', 'macro-F1']]
    tie = TIE_ORDER.get(arm, {})
    ordered = sorted(by.values(),
                     key=lambda r: (-r['accuracy'], tie.get(pretty(r['classifier']), len(ORDER))))
    for r in ordered:
        out.append([pretty(r['classifier']), '%.4f' % r['accuracy'], '%.4f' % r['macro_f1']])
    return out


# ---------------------------------------------------------------- Table 13
def table13(rows, variants):
    def stats(vals):
        a = np.array(vals)
        return [a.mean(), a.std(ddof=0), a.min(), a.max()]

    out = [['Representation', 'Mean Acc.', 'Std Acc.', 'Min Acc.', 'Max Acc.',
            'Mean macro-F1', 'Std macro-F1', 'Mean Acc. (better variant)']]
    groups = []
    famrows_by_label = {}
    for arm in ARMS:
        sub = [r for r in rows if r['representation'] == arm]
        groups.append((ARMNAME[arm] + (' (16)' if arm == 'tfidf' else ' (16)'), sub))
    v2_path = os.path.join(HERE, '..', '..', 'arabert-v2-arm', 'table_frozen_arabertv02_sixteen.csv')
    v2 = read_csv(v2_path)
    if len(v2) != 16:
        raise ValueError('Table 13 expects 16 AraBERT v2 configurations, got %d' % len(v2))
    v2rows = [dict(representation='frozen_arabertv02', classifier=r['model'],
                   accuracy=float(r['test_accuracy']), macro_f1=float(r['macro_f1'])) for r in v2]
    groups.append(('Frozen AraBERT v2 (16)', v2rows))
    famrows_by_label['Frozen AraBERT v2 (16)'] = v2rows
    w2v = read_csv(os.path.join(HERE, 'word2vec_table.csv'))
    for key, label in (('word2vec_cbow', 'Word2Vec CBOW (16)'), ('word2vec_skipgram', 'Word2Vec skip-gram (16)')):
        allrows = [dict(r, representation=key, classifier=r['model']) for r in w2v if r['representation'] == key]
        for r in allrows:
            r['accuracy'] = float(r['accuracy']); r['macro_f1'] = float(r['macro_f1'])
        # The paper's sixteen-row Word2Vec banks use the logistic ElasticNet
        # variant and the unchanged KNN row; the cosine-KNN variant is reported
        # separately and is not substituted in Table 13.
        sub = [r for r in allrows if r['model'] not in ('KNN_cosine_l2', 'ElasticNet')]
        for r in sub:
            r['accuracy'] = float(r['accuracy']); r['macro_f1'] = float(r['macro_f1'])
        groups.append((label, sub))
        famrows_by_label[label] = sub
    # the paper prints the rows in this order
    order = ['TF-IDF (16)', 'Word2Vec CBOW (16)', 'Word2Vec skip-gram (16)',
             'Frozen ARBERT (16)', 'Frozen AraBERT v2 (16)', 'Fine-tuned ARBERT (16)']
    bylabel = {label: sub for label, sub in groups}
    for label in order:
        sub = bylabel[label]
        acc = stats([r['accuracy'] for r in sub])
        f1 = stats([r['macro_f1'] for r in sub])
        arm = sub[0]['representation']
        fam = {}
        famrows = famrows_by_label.get(label, sub)
        for r in famrows:
            f = famkey(pretty(r['classifier']))
            fam[f] = max(fam.get(f, 0.0), r['accuracy'])
        for (a, f), v in variants.items():
            if a == arm and f in fam and arm in ('tfidf', 'frozen'):
                fam[f] = max(fam[f], v)
        out.append([label, '%.4f' % acc[0], '%.4f' % acc[1], '%.4f' % acc[2], '%.4f' % acc[3],
                    '%.4f' % f1[0], '%.4f' % f1[1], '%.4f' % (sum(fam.values()) / len(fam))])
    return out


# ---------------------------------------------------------------- Table 14
def table14(rows):
    out = [['Model', 'TF-IDF', 'Frozen ARBERT', 'Fine-tuned ARBERT']]
    idx = {(r['representation'], pretty(r['classifier'])): r for r in rows}
    for name in ['DecisionTree', 'ExtraTrees', 'HistGradientBoosting', 'KNN', 'LightGBM',
                 'RandomForest', 'SVM', 'XGBoost']:
        out.append([name] + ['%.4f' % idx[(arm, name)]['accuracy'] for arm in ARMS])
    return out


# ---------------------------------------------------------------- Table 15
def table15(rows):
    out = [['Model', 'Frozen ARBERT', 'Fine-tuned ARBERT', 'Gain (pp)']]
    idx = {(r['representation'], pretty(r['classifier'])): r for r in rows}
    order = ['DecisionTree', 'ExtraTrees', 'RandomForest', 'SVM', 'KNN', 'HistGradientBoosting',
             'LightGBM', 'XGBoost', 'CNN', 'Transformer', 'BiGRU', 'BiLSTM', 'GRU', 'MLP', 'LSTM']
    paired = []
    for name in order:
        fz = idx[('frozen', name)]['accuracy']; ft = idx[('finetuned', name)]['accuracy']
        paired.append((name, fz, ft))
    paired.sort(key=lambda x: -(x[2] - x[1]))
    for name, fz, ft in paired:
        out.append([name, '%.4f' % fz, '%.4f' % ft, '+%.2f' % ((ft - fz) * 100)])
    frozen = [r['accuracy'] for r in rows if r['representation'] == 'frozen']
    fine = [r['accuracy'] for r in rows if r['representation'] == 'finetuned']
    out.append(['Mean (16)', '%.4f' % np.mean(frozen), '%.4f' % np.mean(fine),
                '+%.2f' % ((np.mean(fine) - np.mean(frozen)) * 100)])
    return out


# ---------------------------------------------------------------- Table 17
def table17(npz_dir):
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score, roc_auc_score
    from sklearn.preprocessing import label_binarize
    classes = ['Culture', 'Diverse', 'Economy', 'Politics', 'Sports']
    labels = {'tfidf': 'TF-IDF + BiLSTM', 'frozen': 'Frozen ARBERT + BiLSTM', 'finetuned': 'Fine-tuned ARBERT + LSTM'}
    out = [['Configuration', 'Class', 'Precision', 'Recall', 'F1', 'Support', 'Macro AUC']]
    for arm in ARMS:
        z = np.load(os.path.join(npz_dir, 'fit_%s.npz' % arm), allow_pickle=True)
        y, pred, prob = z['y_test'], z['pred'], z['probs']
        p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1, 2, 3, 4])
        auc = roc_auc_score(label_binarize(y, classes=[0, 1, 2, 3, 4]), prob,
                            multi_class='ovr', average='macro')
        for i, c in enumerate(classes):
            out.append([labels[arm], c, '%.4f' % p[i], '%.4f' % r[i], '%.4f' % f[i], str(s[i]), '%.4f' % auc])
    return out



def table16(rows):
    """Table 16: all 48 configurations, descending by accuracy minus macro-F1."""
    rep = {'tfidf': 'TF-IDF', 'frozen': 'Frozen ARBERT', 'finetuned': 'Fine-tuned ARBERT'}
    out = [['Configuration', 'Accuracy (%)', 'macro-F1 (%)', 'Accuracy minus macro-F1 (pp)']]
    def displayed(r):
        accuracy = round(r['accuracy'] * 100, 2)
        macro_f1 = round(r['macro_f1'] * 100, 2)
        return accuracy, macro_f1, round(accuracy - macro_f1, 2)
    ordered = sorted(rows, key=lambda r: -displayed(r)[2])
    for r in ordered:
        accuracy, macro_f1, gap = displayed(r)
        configuration = rep[r['representation']] + ' + ' + pretty(r['classifier'])
        out.append([configuration, '%.2f' % accuracy, '%.2f' % macro_f1, '%.2f' % gap])
    return out

def write(name, table):
    path = os.path.join(OUT, name)
    with open(path, 'w', newline='') as fh:
        csv.writer(fh).writerows(table)
    print('wrote', path, len(table) - 1, 'data rows')


if __name__ == '__main__':
    rows = load_all()
    variants = load_variants()
    for arm, name in (('tfidf', 'table08_tfidf_sixteen.csv'),
                      ('frozen', 'table09_frozen_sixteen.csv'),
                      ('finetuned', 'table10_finetuned_sixteen.csv')):
        write(name, table_by_arm(rows, arm))
    write('table13_representation_summary.csv', table13(rows, variants))
    write('table14_accuracy_across_representations.csv', table14(rows))
    write('table15_frozen_vs_finetuned.csv', table15(rows))
    write('table16_accuracy_macro_f1.csv', table16(rows))
    write('table17_per_class.csv', table17(HERE))
