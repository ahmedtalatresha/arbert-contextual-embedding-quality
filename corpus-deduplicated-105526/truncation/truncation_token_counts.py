#!/usr/bin/env python3
"""Sub-word token counts for the 105,526-document corpus with the ARBERT tokenizer.

Reads the corpus CSV with its split column, tokenizes each document with the ARBERT
WordPiece tokenizer (no truncation), and writes truncation_token_counts.json with the
share of documents above 256 and above 512 sub-word tokens in each partition.

Usage: python3 truncation_token_counts.py corpus_deduplicated_with_splits.csv tokenizer.json
"""
import csv, json, sys, collections
from tokenizers import Tokenizer

corpus, tokfile = sys.argv[1], sys.argv[2]
tok = Tokenizer.from_file(tokfile)
tok.no_truncation()

counts = collections.defaultdict(list)
with open(corpus, encoding='utf-8') as fh:
    for row in csv.DictReader(fh):
        counts[row['split']].append(len(tok.encode(row['text'], add_special_tokens=False).ids))

out = {}
for split, v in counts.items():
    n = len(v)
    v_sorted = sorted(v)
    out[split] = {
        'n': n,
        'over_256': sum(1 for x in v if x > 256),
        'share_over_256': round(sum(1 for x in v if x > 256) / n, 4),
        'over_512': sum(1 for x in v if x > 512),
        'share_over_512': round(sum(1 for x in v if x > 512) / n, 4),
        'median': v_sorted[n // 2],
        'max': max(v),
    }
json.dump(out, open('truncation_token_counts.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
