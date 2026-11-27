"""Shared scoring path for the two transfer benchmarks (TB repurposing + IMPPAT human).

Reuses the load path that infer_residual.py validated against the logged BioSNAP metrics:
config from the run's result_metrics.pt, ABLATION.FUSION_RESIDUAL forced True,
SOLVER.USE_CACHE True, strict state_dict load, model.eval(), sigmoid applied here
because MLPDecoder ends in a bare nn.Linear.

  python transfer_score.py sanity
  python transfer_score.py score <in.csv> <out.csv> [--workers N] [--batch N]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from yacs.config import CfgNode as CN

from configs import get_cfg_defaults
from dataloader import DTIDataset
from models import CMA
from utils import graph_collate_func

ROOT = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.expanduser("~/nisarg/CMA-DTI/result/residual_biosnap_random")
CKPT = os.path.join(RUN_DIR, "best_model.pth")
MAX_NODES = 290
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_cfg():
    saved = torch.load(os.path.join(RUN_DIR, "result_metrics.pt"),
                       map_location="cpu", weights_only=False)
    cfg = get_cfg_defaults()
    cfg.merge_from_file(os.path.join(ROOT, "configs", "CMA.yaml"))
    cfg.merge_from_other_cfg(CN(saved["config"]))
    cfg.SOLVER.USE_CACHE = True
    cfg.ABLATION.FUSION_RESIDUAL = True
    cfg.freeze()
    return cfg, saved


def build_model(cfg):
    model = CMA(protbert_model_path=os.path.join(ROOT, "esm2_model"),
                chemberta_model_path=os.path.join(ROOT, "chemberta_model"),
                device=device, **cfg).to(device)
    state = torch.load(CKPT, map_location=device, weights_only=True)

    # Report the key diff before trusting the load. With FUSION_RESIDUAL off this prints
    # exactly two unexpected keys (fusion_residual_norm.weight/.bias) and no missing keys,
    # which is the silent-wrong-scores case, so refuse to continue on any mismatch.
    inc = model.load_state_dict(state, strict=False)
    print(f"[load] missing keys   ({len(inc.missing_keys)}): {list(inc.missing_keys)}")
    print(f"[load] unexpected keys({len(inc.unexpected_keys)}): {list(inc.unexpected_keys)}")
    if inc.missing_keys or inc.unexpected_keys:
        sys.exit("[load] ABORT: state_dict does not match the model. "
                 "Check ABLATION.FUSION_RESIDUAL.")
    model.load_state_dict(state, strict=True)
    del state

    assert model.use_fusion_residual is True, "residual branch is off"
    assert hasattr(model, "fusion_residual_norm"), "fusion_residual_norm was never created"
    model.eval()
    assert model.mlp_classifier.bn1.training is False, "MLPDecoder BatchNorm still in train mode"
    print(f"[load] strict=True OK | use_fusion_residual={model.use_fusion_residual} | "
          f"bn1.training={model.mlp_classifier.bn1.training} | device={device}")
    return model


def score_frame(model, df, batch=64, workers=0, tag=""):
    """df needs SMILES, Protein, Y. Returns (logits, probs) aligned to df row order."""
    for col in ("SMILES", "Protein", "Y"):
        assert col in df.columns, f"missing column {col}"
    df = df.reset_index(drop=True)
    loader = DataLoader(DTIDataset(np.arange(len(df)), df, max_drug_nodes=MAX_NODES),
                        batch_size=batch, shuffle=False, num_workers=workers,
                        drop_last=False, collate_fn=graph_collate_func)
    logits = []
    n, total = 0, len(df)
    with torch.no_grad():
        for v_d, smiles, proteins, _ in loader:
            score, _ = model(v_d.to(device), smiles, proteins, mode="eval")
            logits.append(score.squeeze(1).float().cpu())
            n += len(smiles)
            if n % (batch * 100) == 0 or n == total:
                print(f"\r[score]{tag} {n}/{total}", end="", flush=True)
    print()
    logits = torch.cat(logits)
    assert len(logits) == total, f"{len(logits)} scores for {total} rows"
    return logits.numpy(), torch.sigmoid(logits).numpy()


def cmd_sanity(a):
    from sklearn.metrics import roc_auc_score, average_precision_score
    cfg, saved = build_cfg()
    model = build_model(cfg)
    df = pd.read_csv(os.path.join(ROOT, "datasets", "biosnap", "random", "test.csv"))
    logit, prob = score_frame(model, df, batch=cfg.SOLVER.BATCH_SIZE, tag=" biosnap/random/test")
    auroc = roc_auc_score(df.Y, prob)
    auprc = average_precision_score(df.Y, prob)
    log = saved["test_metrics"]
    print(f"\n[step0] rows={len(df)}  pos={int(df.Y.sum())}")
    print(f"[step0] AUROC  recomputed {auroc:.4f}   logged {log['auroc']:.4f}   "
          f"diff {auroc - log['auroc']:+.4f}")
    print(f"[step0] AUPRC  recomputed {auprc:.4f}   logged {log['auprc']:.4f}   "
          f"diff {auprc - log['auprc']:+.4f}")
    ok = abs(auroc - log["auroc"]) < 0.002 and abs(auprc - log["auprc"]) < 0.002
    print("[step0] " + ("PASS" if ok else "FAIL -- do not continue"))
    sys.exit(0 if ok else 1)


def cmd_score(a):
    cfg, _ = build_cfg()
    model = build_model(cfg)
    df = pd.read_csv(a.inp)
    print(f"[in] {a.inp}  rows={len(df)}")
    logit, prob = score_frame(model, df, batch=a.batch, workers=a.workers,
                              tag=" " + os.path.basename(a.inp))
    df["logit"] = logit
    df["score"] = prob
    df.to_csv(a.out, index=False)
    print(f"[out] {a.out}  rows={len(df)}  "
          f"score min={prob.min():.4f} med={np.median(prob):.4f} max={prob.max():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sanity")
    s.set_defaults(fn=cmd_sanity)
    c = sub.add_parser("score")
    c.add_argument("inp")
    c.add_argument("out")
    c.add_argument("--batch", type=int, default=64)
    c.add_argument("--workers", type=int, default=0)
    c.set_defaults(fn=cmd_score)
    a = ap.parse_args()
    a.fn(a)
