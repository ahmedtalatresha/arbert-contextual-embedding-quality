"""Rebuild the exact ARBERT-paper split from the distributed corpus CSV.

Usage: python3 build_split.py /path/to/arabic_dataset_classifiction.csv [outdir]
Writes split_indices.csv, duplicates_removed.csv, rows_dropped_no_text.csv, test_fingerprint.json
and asserts the expected sizes and test fingerprint. No document text is written anywhere.
"""
import sys, json, hashlib, re, unicodedata
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

CSV = Path(sys.argv[1] if len(sys.argv) > 1 else "arabic_dataset_classifiction.csv")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
OUT.mkdir(parents=True, exist_ok=True)

EXPECT = dict(train=73868, val=15829, test=15829)
EXPECT_FP = "abf0ba482bcefdc4d71a116d68101b7f"
CLASS_NAMES = {0: "Culture", 1: "Diverse", 2: "Economy", 3: "Politics", 4: "Sports"}

df = pd.read_csv(CSV)
if "targe" in df.columns and "target" not in df.columns:
    df = df.rename(columns={"targe": "target"})
df["source_row"] = np.arange(len(df))          # 0-based data row in the distributed CSV
raw_rows = len(df)

df = df.dropna(subset=["text", "target"]).reset_index(drop=True)
usable = len(df)
dropped = df  # placeholder
# rows with no text / no label, recorded before the drop
no_text = pd.read_csv(CSV)
if "targe" in no_text.columns and "target" not in no_text.columns:
    no_text = no_text.rename(columns={"targe": "target"})
mask_bad = no_text["text"].isna() | no_text["target"].isna()
pd.DataFrame({"source_row": np.flatnonzero(mask_bad.values)}).to_csv(OUT / "rows_dropped_no_text.csv", index=False)

_HARAKAT = re.compile("[\u064B-\u0652\u0670\u0640]")
def _norm(t):
    t = unicodedata.normalize("NFKC", str(t))
    t = _HARAKAT.sub("", t)
    t = re.sub(r"[^\w\s\u0600-\u06FF]", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()

df["_h"] = [hashlib.md5(_norm(t).encode("utf-8")).hexdigest() for t in df["text"]]
first = df.drop_duplicates(subset="_h", keep="first")[["_h", "source_row"]].rename(columns={"source_row": "kept_source_row"})
dups = df.merge(first, on="_h", how="left")
removed = dups[dups["source_row"] != dups["kept_source_row"]][["source_row", "kept_source_row"]]
removed.sort_values("source_row").to_csv(OUT / "duplicates_removed.csv", index=False)

df = df.drop_duplicates(subset="_h", keep="first").drop(columns=["_h"]).reset_index(drop=True)
print("raw %d | usable %d | distinct %d | removed %d" % (raw_rows, usable, len(df), len(removed)))

idx_all = np.arange(len(df))
tr_idx, tmp_idx = train_test_split(idx_all, test_size=0.30, random_state=42, stratify=df["target"])
va_idx, te_idx = train_test_split(tmp_idx, test_size=0.50, random_state=42, stratify=df["target"].iloc[tmp_idx])
tr_idx, va_idx, te_idx = np.sort(tr_idx), np.sort(va_idx), np.sort(te_idx)

SPLIT = {"train": df.iloc[tr_idx].reset_index(drop=True),
         "val": df.iloc[va_idx].reset_index(drop=True),
         "test": df.iloc[te_idx].reset_index(drop=True)}
TEST_FP = hashlib.md5(("\u0001".join(SPLIT["test"]["text"].astype(str)) + "|%d" % len(SPLIT["test"])).encode("utf-8")).hexdigest()

got = {k: len(v) for k, v in SPLIT.items()}
print("sizes", got, "fingerprint", TEST_FP)
assert got == EXPECT, "size mismatch %s vs %s" % (got, EXPECT)
assert TEST_FP == EXPECT_FP, "fingerprint mismatch %s" % TEST_FP

rows = []
for name, idx in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
    sub = df.iloc[idx]
    rows.append(pd.DataFrame({
        "row_id": idx,
        "source_row": sub["source_row"].values,
        "label": sub["target"].astype(int).values,
        "class_name": [CLASS_NAMES[int(v)] for v in sub["target"].values],
        "split": name,
    }))
out = pd.concat(rows).sort_values("row_id")
out.to_csv(OUT / "split_indices.csv", index=False)
for name, idx in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
    (OUT / ("%s_row_ids.txt" % name)).write_text("\n".join(str(int(i)) for i in idx) + "\n")

(OUT / "test_fingerprint.json").write_text(json.dumps({
    "test_fingerprint": TEST_FP, "n_test": int(len(SPLIT["test"])),
    "method": "md5 of the ordered test documents joined by U+0001 plus '|<n_test>', texts as str()",
    "corpus": "arabic_dataset_classifiction.csv (111,728 rows; 2,939 without text dropped; 3,263 exact duplicates removed -> 105,526)",
    "split": "sklearn train_test_split, test_size=0.30 then 0.50, random_state=42, stratified on target",
}, indent=1))
print("wrote", sorted(p.name for p in OUT.iterdir()))
