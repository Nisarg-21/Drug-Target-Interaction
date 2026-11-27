"""Inference-only pass of the residual CMA checkpoints on the BioSNAP cold test sets.

Writes per-pair predictions to result/failure_analysis/residual_<split>_test.csv and
compares AUROC / AUPRC / F1 recomputed from those CSVs against the logged test metrics.
"""
import os

import pandas as pd
import torch
from torch.utils.data import DataLoader
from yacs.config import CfgNode as CN
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

from configs import get_cfg_defaults
from dataloader import DTIDataset
from models import CMA
from utils import graph_collate_func

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "result", "failure_analysis")
CACHE_DIRS = [os.path.join(ROOT, "cache", d) for d in ("esm", "chemberta")]
EXPECTED_ROWS = {"cold_drug": 5304, "cold_protein": 5441}
LOGGED = {"cold_drug": (0.8843, 0.8860, 0.8002), "cold_protein": (0.8673, 0.8764, 0.7960)}
TOL = 0.002
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cache_snapshot():
    return {d: set(os.listdir(d)) for d in CACHE_DIRS}


def build_ids():
    full = pd.read_csv(os.path.join(ROOT, "datasets", "biosnap", "full.csv"))
    drugs = pd.DataFrame({"smiles": pd.unique(full["SMILES"])})
    drugs.insert(0, "drug_id", [f"D{i:04d}" for i in range(1, len(drugs) + 1)])
    prots = pd.DataFrame({"sequence": pd.unique(full["Protein"])})
    prots.insert(0, "protein_id", [f"P{i:04d}" for i in range(1, len(prots) + 1)])
    drugs.to_csv(os.path.join(OUT_DIR, "ids_drug.csv"), index=False)
    prots.to_csv(os.path.join(OUT_DIR, "ids_protein.csv"), index=False)
    return dict(zip(drugs.smiles, drugs.drug_id)), dict(zip(prots.sequence, prots.protein_id))


def run_split(split, drug_ids, prot_ids):
    run_dir = os.path.join(ROOT, "result", f"residual_biosnap_{split}")
    saved = torch.load(os.path.join(run_dir, "result_metrics.pt"), map_location="cpu", weights_only=False)
    cfg = get_cfg_defaults()
    cfg.merge_from_other_cfg(CN(saved["config"]))
    cfg.ABLATION.FUSION_RESIDUAL = True
    cfg.SOLVER.USE_CACHE = True
    thred = float(saved["test_metrics"]["thred_optim"])

    model = CMA(protbert_model_path=os.path.join(ROOT, "esm2_model"),
                chemberta_model_path=os.path.join(ROOT, "chemberta_model"),
                device=device, **cfg).to(device)
    state = torch.load(os.path.join(run_dir, "best_model.pth"), map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.eval()

    # same dataset / collate / params as main.py's test loader
    df = pd.read_csv(os.path.join(ROOT, "datasets", "biosnap", split, "test.csv"))
    loader = DataLoader(DTIDataset(df.index.values, df), batch_size=cfg.SOLVER.BATCH_SIZE, shuffle=False,
                        num_workers=cfg.SOLVER.NUM_WORKERS, drop_last=False, collate_fn=graph_collate_func)

    bce = torch.nn.BCELoss(reduction="none")
    probs, losses = [], []
    with torch.no_grad():
        for v_d, smiles, proteins, labels in loader:
            score, _ = model(v_d.to(device), smiles, proteins, mode="eval")
            prob = torch.sigmoid(score).squeeze(1)  # as in models.binary_cross_entropy
            probs.extend(prob.cpu().tolist())
            losses.extend(bce(prob, labels.float().to(device)).cpu().tolist())
    del model
    torch.cuda.empty_cache()

    out = pd.DataFrame({
        "row_idx": df.index.values,
        "drug_id": df["SMILES"].map(drug_ids),
        "smiles": df["SMILES"],
        "protein_id": df["Protein"].map(prot_ids),
        "sequence": df["Protein"],
        "label": df["Y"].astype(int),
        "prob": probs,
    })
    out["pred"] = (out["prob"] >= thred).astype(int)
    out["bce_loss"] = losses
    assert len(out) == len(df) == EXPECTED_ROWS[split], f"{split}: {len(out)} rows"
    assert out[["drug_id", "protein_id"]].notna().all().all(), f"{split}: unmapped drug/protein IDs"
    path = os.path.join(OUT_DIR, f"residual_{split}_test.csv")
    out.to_csv(path, index=False)

    csv = pd.read_csv(path)
    got = (roc_auc_score(csv.label, csv.prob), average_precision_score(csv.label, csv.prob),
           f1_score(csv.label, csv.pred))
    return path, got


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    before = cache_snapshot()
    drug_ids, prot_ids = build_ids()
    rows = []
    for split in EXPECTED_ROWS:
        path, got = run_split(split, drug_ids, prot_ids)
        for name, g, l in zip(("AUROC", "AUPRC", "F1"), got, LOGGED[split]):
            flag = "  <-- DIFF > 0.002" if abs(g - l) > TOL else ""
            rows.append(f"{split:<13s}{name:<7s} logged {l:.4f}  recomputed {g:.4f}  diff {g - l:+.4f}{flag}")
        rows.append(f"{split:<13s}-> {path}")
    after = cache_snapshot()
    new = {d: sorted(after[d] - before[d]) for d in CACHE_DIRS if after[d] - before[d]}
    assert not new, f"new files written to cache/: {new}"
    print("\n".join(rows))
