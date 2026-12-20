"""Write nnU-Net splits_final.json with one fold that reproduces the thesis split.

train: patients in neither thesis validation list (bladder/rectum), P001-P132
val:   the union of both thesis validation lists + the 12 unseen patients P133-P144
(nnU-Net has no early stopping, so the 'val' fold is only used for evaluation.)
"""
import csv, json, os

VAL_RECTUM = ['P005', 'P007', 'P029', 'P031', 'P033', 'P037', 'P043', 'P048', 'P051', 'P052', 'P060', 'P061', 'P063',
              'P066', 'P068', 'P073', 'P074', 'P082', 'P100', 'P112', 'P114', 'P120', 'P122', 'P124', 'P129', 'P131']
VAL_BLADDER = ['P012', 'P019', 'P027', 'P031', 'P038', 'P045', 'P047', 'P050', 'P051', 'P055', 'P056', 'P060', 'P062',
               'P065', 'P067', 'P068', 'P090', 'P107', 'P109', 'P112', 'P116', 'P118', 'P119', 'P124', 'P127', 'P132']
UNSEEN = [f"P{i:03d}" for i in range(133, 145)]

raw = os.path.expanduser("~/Datasets/nnUNet_raw/Dataset501_PelvisCBCT")
pre = os.path.expanduser("~/Datasets/nnUNet_preprocessed/Dataset501_PelvisCBCT")
cases = [r for r in csv.DictReader(open(os.path.join(raw, "cases.csv"))) if r["status"] == "ok"]
held = set(VAL_RECTUM) | set(VAL_BLADDER) | set(UNSEEN)
train = [c["case"] for c in cases if c["pat_id"] not in held]
val = [c["case"] for c in cases if c["pat_id"] in held]
json.dump([{"train": train, "val": val}], open(os.path.join(pre, "splits_final.json"), "w"), indent=1)
print(f"train {len(train)} cases / {len({c['pat_id'] for c in cases if c['pat_id'] not in held})} patients, val {len(val)} cases")
