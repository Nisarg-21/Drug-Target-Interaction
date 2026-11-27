"""Build the per-dataset id maps used by every arm on that dataset.

biosnap   : reuse result/failure_analysis/ids_{drug,protein}.csv (D####/P####) verbatim.
            Asserts every random-split SMILES/sequence is covered; aborts otherwise.
bindingdb : new ids BDD#####/BDP#####, assigned in sorted order of the raw string over the
            union of the random train/val/test splits, so they are deterministic.

Writes result/failure_analysis_random/_ids/<dataset>_{drug,protein}_ids.csv
"""
import os
import sys
import pandas as pd

ROOT = "/home/dmlab/nisarg/CMA-DTI"
OUT = os.path.join(ROOT, "result/failure_analysis_random/_ids")
os.makedirs(OUT, exist_ok=True)


def split_frames(ds):
    return [pd.read_csv(os.path.join(ROOT, f"datasets/{ds}/random/{s}.csv")) for s in ("train", "val", "test")]


# biosnap
frames = split_frames("biosnap")
smiles = pd.unique(pd.concat([f.SMILES for f in frames]))
seqs = pd.unique(pd.concat([f.Protein for f in frames]))
old_d = pd.read_csv(os.path.join(ROOT, "result/failure_analysis/ids_drug.csv"))
old_p = pd.read_csv(os.path.join(ROOT, "result/failure_analysis/ids_protein.csv"))
assert old_d.smiles.is_unique and old_d.drug_id.is_unique
assert old_p.sequence.is_unique and old_p.protein_id.is_unique
miss_d = set(smiles) - set(old_d.smiles)
miss_p = set(seqs) - set(old_p.sequence)
if miss_d or miss_p:
    sys.exit(f"biosnap: existing id map does not cover {len(miss_d)} drugs / {len(miss_p)} proteins - abort")
old_d[old_d.smiles.isin(smiles)].to_csv(os.path.join(OUT, "biosnap_drug_ids.csv"), index=False)
old_p[old_p.sequence.isin(seqs)].to_csv(os.path.join(OUT, "biosnap_protein_ids.csv"), index=False)
print(f"biosnap: {len(smiles)} drugs, {len(seqs)} proteins (reused existing map)")

# bindingdb
frames = split_frames("bindingdb")
smiles = sorted(pd.unique(pd.concat([f.SMILES for f in frames])))
seqs = sorted(pd.unique(pd.concat([f.Protein for f in frames])))
pd.DataFrame({"drug_id": [f"BDD{i:05d}" for i in range(1, len(smiles) + 1)], "smiles": smiles}) \
    .to_csv(os.path.join(OUT, "bindingdb_drug_ids.csv"), index=False)
pd.DataFrame({"protein_id": [f"BDP{i:05d}" for i in range(1, len(seqs) + 1)], "sequence": seqs}) \
    .to_csv(os.path.join(OUT, "bindingdb_protein_ids.csv"), index=False)
print(f"bindingdb: {len(smiles)} drugs, {len(seqs)} proteins (new map)")
