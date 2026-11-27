"""Failure analysis of the residual CMA model on the BioSNAP cold-drug / cold-protein test sets.

Reads the per-pair CSVs written by infer_residual.py, adds per-entity novelty and property
features, and writes per-entity CSVs plus a quartile / worst-entity summary. CPU only;
cache/esm/ is only read.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import roc_auc_score

from models import _CACHE_ROOT, _sequence_cache_key

RDLogger.DisableLog("rdApp.*")
ROOT = os.path.dirname(os.path.abspath(__file__))
FA = os.path.join(ROOT, "result", "failure_analysis")
DATA = os.path.join(ROOT, "datasets", "biosnap")
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def per_entity(pairs, key):
    pairs = pairs.assign(error=(pairs.pred != pairs.label).astype(float))
    return pairs.groupby(key, sort=False).agg(
        n_pairs=("label", "size"), pos_frac=("label", "mean"),
        mean_bce=("bce_loss", "mean"), error_rate=("error", "mean"))


def drug_table():
    pairs = pd.read_csv(os.path.join(FA, "residual_cold_drug_test.csv"))
    ent = per_entity(pairs, "drug_id").join(pairs.groupby("drug_id").smiles.first())
    train_fps = [MORGAN.GetFingerprint(m) for m in map(Chem.MolFromSmiles,
                 pd.read_csv(os.path.join(DATA, "cold_drug", "train.csv")).SMILES.unique()) if m is not None]
    feats = []
    for smi in ent.smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            feats.append([np.nan] * 5 + [None])
            continue
        feats.append([max(DataStructs.BulkTanimotoSimilarity(MORGAN.GetFingerprint(mol), train_fps)),
                      mol.GetNumHeavyAtoms(), rdMolDescriptors.CalcNumRings(mol), Descriptors.MolWt(mol),
                      Crippen.MolLogP(mol), MurckoScaffold.MurckoScaffoldSmiles(mol=mol)])
    ent = ent.join(pd.DataFrame(feats, index=ent.index, columns=[
        "max_tanimoto", "heavy_atoms", "num_rings", "mol_wt", "logp", "murcko_scaffold"]))
    ent.to_csv(os.path.join(FA, "residual_cold_drug_per_drug.csv"))
    return pairs, ent


def esm_mean(seq):
    # cached record: unpadded [L, 1280] last-layer states, row 0 = <cls>, row L-1 = <eos>
    rec = torch.load(os.path.join(_CACHE_ROOT, "esm", f"{_sequence_cache_key(seq)}.pt"),
                     map_location="cpu", weights_only=True)
    return rec["features"][1:rec["length"] - 1].mean(0)


def protein_table():
    pairs = pd.read_csv(os.path.join(FA, "residual_cold_protein_test.csv"))
    ent = per_entity(pairs, "protein_id").join(pairs.groupby("protein_id").sequence.first())
    train = torch.nn.functional.normalize(torch.stack([esm_mean(s) for s in
            pd.read_csv(os.path.join(DATA, "cold_protein", "train.csv")).Protein.unique()]), dim=1)
    test = torch.nn.functional.normalize(torch.stack([esm_mean(s) for s in ent.sequence]), dim=1)
    ent["max_esm_cos"] = (test @ train.T).max(1).values.numpy()
    ent["seq_len"] = ent.sequence.str.len()
    ent.to_csv(os.path.join(FA, "residual_cold_protein_per_protein.csv"))
    return pairs, ent


def quartiles(pairs, ent, key, feat):
    binned = pd.qcut(ent[feat], 4, duplicates="drop")
    p = pairs.assign(bin=pairs[key].map(binned), error=(pairs.pred != pairs.label).astype(float))
    rows = []
    for b, g in p.groupby("bin", observed=True):
        rows.append({"bin": str(b), "n_entities": g[key].nunique(), "n_pairs": len(g),
                     "pos_frac": g.label.mean(), "mean_bce": g.bce_loss.mean(), "error_rate": g.error.mean(),
                     "auroc": roc_auc_score(g.label, g.prob) if g.label.nunique() == 2 else np.nan})
    return f"-- {feat} quartiles (pair-level metrics within bin)\n" + \
        pd.DataFrame(rows).to_string(index=False, float_format="%.3f")


def worst(ent, cols):
    w = ent[ent.n_pairs >= 3].nlargest(10, "mean_bce")[cols]
    return "-- 10 worst by mean_bce (n_pairs >= 3)\n" + w.to_string(float_format="%.3f")


if __name__ == "__main__":
    d_pairs, d_ent = drug_table()
    p_pairs, p_ent = protein_table()
    base = ["n_pairs", "pos_frac", "mean_bce", "error_rate"]
    summary = "\n\n".join([
        f"=== COLD DRUG ({len(d_ent)} test drugs, {len(d_pairs)} pairs)",
        quartiles(d_pairs, d_ent, "drug_id", "max_tanimoto"),
        quartiles(d_pairs, d_ent, "drug_id", "heavy_atoms"),
        worst(d_ent, base + ["max_tanimoto", "heavy_atoms", "smiles"]),
        f"=== COLD PROTEIN ({len(p_ent)} test proteins, {len(p_pairs)} pairs)",
        quartiles(p_pairs, p_ent, "protein_id", "max_esm_cos"),
        quartiles(p_pairs, p_ent, "protein_id", "seq_len"),
        worst(p_ent, base + ["max_esm_cos", "seq_len"]),
    ])
    with open(os.path.join(FA, "residual_summary.txt"), "w") as f:
        f.write(summary + "\n")
    print(summary)
