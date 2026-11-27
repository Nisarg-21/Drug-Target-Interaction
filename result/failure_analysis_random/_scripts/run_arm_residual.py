"""Inference-only rescoring of one residual-ablation arm on its random TEST split.

No training, no weight changes. model.eval() + torch.no_grad() for every forward.
Checkpoint opened read-only. Shared embedding caches are read-only; misses are computed
and written ONLY under result/failure_analysis_random/_cache/.
"""
import argparse
import ast
import datetime
import hashlib
import json
import os
import platform
import re
import sys

ROOT = "/home/dmlab/nisarg/CMA-DTI"
OUT_ROOT = os.path.join(ROOT, "result/failure_analysis_random")
SRC = os.path.join(OUT_ROOT, "_src/ablation-residual-v2")
SRC_BRANCH, SRC_COMMIT = "ablation-residual-v2", "6ad3640"
VRAM_CAP_MIB = 10240
MIN_FREE_MIB = 8192
SEED = 42
BATCH_SIZE = 16
ESM_PATH = "facebook/esm2_t33_650M_UR50D"      # as in the logged runs; resolved offline from HF cache
CHEMBERTA_PATH = os.path.join(ROOT, "chemberta_model")

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)              # e.g. A_biosnap_residual
ap.add_argument("--dataset", required=True, choices=["biosnap", "bindingdb"])
ap.add_argument("--ckpt", required=True)
ap.add_argument("--log", required=True)              # training log, for logged config + AUROC
args = ap.parse_args()

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, SRC)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

# ---- VRAM guard + cap, before anything touches the GPU allocator ----------------------------
assert torch.cuda.is_available(), "no CUDA"
free_b, total_b = torch.cuda.mem_get_info(0)
free_mib, total_mib = free_b / 2**20, total_b / 2**20
print(f"VRAM free {free_mib:.0f} MiB / total {total_mib:.0f} MiB")
if free_mib < MIN_FREE_MIB:
    sys.exit(f"ABORT: free VRAM {free_mib:.0f} MiB < {MIN_FREE_MIB} MiB")
if free_mib - 2048 < VRAM_CAP_MIB:
    sys.exit(f"ABORT: free headroom minus 2GB margin ({free_mib - 2048:.0f} MiB) is below the 10 GB cap")
cap_fraction = VRAM_CAP_MIB / total_mib
torch.cuda.set_per_process_memory_fraction(cap_fraction, 0)
device = torch.device("cuda:0")

import models as M
from models import CMA
from configs import get_cfg_defaults
from dataloader import DTIDataset
from utils import set_seed, graph_collate_func
import dgl, dgllife, transformers, sklearn

set_seed(SEED)

# ---- read-through cache: shared cache read-only, misses go to our private dir ---------------
cache_stats = {}


def make_cached_encode(shared_dir, private_dir, name):
    os.makedirs(private_dir, exist_ok=True)
    cache_stats[name] = {"shared_hits": 0, "private_hits": 0, "computed": 0}

    def _encode(sequences, _ignored_cache_dir, encode_one, dev):
        records = []
        for s in sequences:
            key = M._sequence_cache_key(s)
            rec = None
            for d, tag in ((private_dir, "private_hits"), (shared_dir, "shared_hits")):
                p = os.path.join(d, f"{key}.pt")
                if os.path.exists(p):
                    rec = torch.load(p, map_location="cpu", weights_only=True)
                    cache_stats[name][tag] += 1
                    break
            if rec is None:
                feats = encode_one(s)
                rec = {"features": feats.detach().to("cpu"), "length": int(feats.shape[0])}
                M._atomic_torch_save(rec, os.path.join(private_dir, f"{key}.pt"))
                cache_stats[name]["computed"] += 1
            records.append(rec)
        max_len = max(r["length"] for r in records)
        dim, dt = records[0]["features"].shape[-1], records[0]["features"].dtype
        feats = torch.zeros(len(records), max_len, dim, dtype=dt, device=dev)
        mask = torch.zeros(len(records), max_len, dtype=torch.long, device=dev)
        for i, r in enumerate(records):
            feats[i, :r["length"]] = r["features"].to(device=dev, dtype=dt)
            mask[i, :r["length"]] = 1
        return feats, mask
    return _encode


esm_enc = make_cached_encode(os.path.join(ROOT, "cache/esm"), os.path.join(OUT_ROOT, "_cache/esm"), "esm")
chem_enc = make_cached_encode(os.path.join(ROOT, "cache/chemberta"), os.path.join(OUT_ROOT, "_cache/chemberta"), "chemberta")

# ---- config: defaults + branch yaml + residual flag, checked against the training log --------
cfg = get_cfg_defaults()
cfg.merge_from_file(os.path.join(SRC, "configs/CMA.yaml"))
cfg.merge_from_list(["ABLATION.FUSION_RESIDUAL", True])
assert cfg.ABLATION.FUSION_RESIDUAL is True
assert cfg.SOLVER.SEED == SEED and cfg.SOLVER.USE_CACHE is True

log_text = open(args.log, errors="replace").read()
hp_line = re.search(r"^Hyperparameters: (\{.*\})$", log_text, re.M).group(1)
logged_cfg = eval(hp_line, {"__builtins__": {}}, {"CfgNode": dict})   # literal dict in the log
ours = json.loads(json.dumps(cfg))
for sec in logged_cfg:
    for k, v in logged_cfg[sec].items():
        if (sec, k) == ("RESULT", "OUTPUT_DIR"):
            continue
        assert ours[sec][k] == v, f"config mismatch vs log: {sec}.{k} ours={ours[sec][k]} log={v}"
assert set(logged_cfg) == set(ours) - set(), f"config sections differ: {set(logged_cfg) ^ set(ours)}"
logged_auroc = float(re.findall(r"Test at Best Model of Epoch \d+ .*? AUROC ([0-9.]+)", log_text)[-1])
print(f"config matches training log; logged test AUROC {logged_auroc}")

# ---- model + strict load -------------------------------------------------------------------
model = CMA(protbert_model_path=ESM_PATH, chemberta_model_path=CHEMBERTA_PATH, device=device, **cfg).to(device)
assert model.use_fusion_residual and hasattr(model, "fusion_residual_norm"), "residual layer not constructed"
model.protein_extractor.use_cache = True
model.chemberta_encoder.use_cache = True
M._encode_with_cache = None   # nothing may fall through to the shared-writing helper


def _prot_forward(self, seqs):
    return esm_enc(seqs, None, self._encode_one, self.model.device)


def _chem_forward(self, smiles):
    return chem_enc(smiles, None, self._encode_one, self.model.device)


import types
model.protein_extractor.forward = types.MethodType(_prot_forward, model.protein_extractor)
model.chemberta_encoder.forward = types.MethodType(_chem_forward, model.chemberta_encoder)

with open(args.ckpt, "rb") as fh:                       # read-only
    state = torch.load(fh, map_location="cpu", weights_only=True)
res = model.load_state_dict(state, strict=True)
missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
assert not missing and not unexpected, f"ABORT: missing={missing} unexpected={unexpected}"
n_ckpt_keys = len(state)
del state
print(f"strict load OK: {n_ckpt_keys} keys, 0 missing, 0 unexpected")

model.eval()
assert not any(m.training for m in model.modules()), "some module still in training mode"

# ---- data -----------------------------------------------------------------------------------
dpath = os.path.join(ROOT, f"datasets/{args.dataset}/random")
df_test = pd.read_csv(os.path.join(dpath, "test.csv"))
df_train = pd.read_csv(os.path.join(dpath, "train.csv"))
loader = DataLoader(DTIDataset(df_test.index.values, df_test), batch_size=BATCH_SIZE, shuffle=False,
                    drop_last=False, num_workers=0, collate_fn=graph_collate_func)

logits, labels = [], []
with torch.no_grad():
    for i, (v_d, smiles, prots, y) in enumerate(loader):
        score, _att = model(v_d.to(device), smiles, prots, mode="eval")
        logits.append(score.squeeze(1).double().cpu())
        labels.append(y.double())
        if i % 50 == 0:
            print(f"batch {i}/{len(loader)}", flush=True)
logits = torch.cat(logits).numpy()
y_true = torch.cat(labels).numpy()
prob = 1.0 / (1.0 + np.exp(-logits))
assert len(logits) == len(df_test)
assert np.array_equal(y_true, df_test.Y.to_numpy(dtype=float))

gate_auroc = float(roc_auc_score(y_true, prob))
gate_pass = round(gate_auroc, 4) == round(logged_auroc, 4)
print(f"SANITY GATE: rescored AUROC {gate_auroc:.6f} vs logged {logged_auroc:.6f} "
      f"(|diff| {abs(gate_auroc - logged_auroc):.2e}) -> {'PASS' if gate_pass else 'FAIL'}")

arm_dir = os.path.join(OUT_ROOT, args.arm)
os.makedirs(arm_dir, exist_ok=True)

sha = hashlib.sha256()
with open(args.ckpt, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 24), b""):
        sha.update(chunk)


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


meta = {
    "arm": args.arm,
    "dataset": args.dataset,
    "split": "random",
    "generated": datetime.datetime.now().isoformat(timespec="seconds"),
    "checkpoint_path": args.ckpt,
    "checkpoint_sha256": sha.hexdigest(),
    "checkpoint_keys": n_ckpt_keys,
    "strict_load": {"strict": True, "missing_keys": missing, "unexpected_keys": unexpected},
    "source_code": {"branch": SRC_BRANCH, "commit": SRC_COMMIT, "exported_to": SRC, "method": "git archive"},
    "training_log": args.log,
    "config_dump": json.loads(json.dumps(cfg)),
    "config_matches_training_log": True,
    "ablation_flags": dict(cfg.ABLATION),
    "model_use_fusion_residual": bool(model.use_fusion_residual),
    "protein_encoder": f"ESM-2 650M ({ESM_PATH}), 1280-dim, cached features",
    "chemberta_path": CHEMBERTA_PATH,
    "seed": SEED,
    "batch_size": BATCH_SIZE,
    "model_eval": True, "no_grad": True,
    "versions": {"python": platform.python_version(), "torch": torch.__version__, "dgl": dgl.__version__,
                 "dgllife": dgllife.__version__, "transformers": transformers.__version__,
                 "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
                 "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)},
    "vram": {"cap_mib": VRAM_CAP_MIB, "cap_fraction": cap_fraction, "total_mib": round(total_mib),
             "free_at_start_mib": round(free_mib),
             "peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 2**20),
             "peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / 2**20)},
    "embedding_cache": {"shared_dirs_read_only": [os.path.join(ROOT, "cache/esm"), os.path.join(ROOT, "cache/chemberta")],
                        "private_dir": os.path.join(OUT_ROOT, "_cache"), "stats_per_lookup": cache_stats},
    "dataset_files_md5": {s: md5_file(os.path.join(dpath, f"{s}.csv")) for s in ("train", "val", "test")},
    "sanity_gate": {"rescored_test_auroc": gate_auroc, "logged_test_auroc": logged_auroc,
                    "abs_diff": abs(gate_auroc - logged_auroc), "match_4dp": gate_pass},
    "esmif1_proteins_without_alphafold_structure": None,
    "notes": "Not an ESM-IF1 arm; field not applicable. logit = model forward output; prob = sigmoid(logit). "
             "No calibration, no transform, no threshold.",
}

if not gate_pass:
    with open(os.path.join(arm_dir, "gate_failed_run_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    sys.exit("ABORT ARM: sanity gate failed; no CSVs written")

# ---- ids + output files ----------------------------------------------------------------------
dmap = pd.read_csv(os.path.join(OUT_ROOT, f"_ids/{args.dataset}_drug_ids.csv")).set_index("smiles").drug_id
pmap = pd.read_csv(os.path.join(OUT_ROOT, f"_ids/{args.dataset}_protein_ids.csv")).set_index("sequence").protein_id

per_pair = pd.DataFrame({"arm": args.arm, "drug_id": df_test.SMILES.map(dmap), "protein_id": df_test.Protein.map(pmap),
                         "y_true": df_test.Y.astype(int), "logit": logits, "prob": prob})
assert per_pair.drug_id.notna().all() and per_pair.protein_id.notna().all()

tr_p = df_train.groupby("Protein").Y.agg(n_train_pairs="size", n_train_pos="sum")
te_p = df_test.groupby("Protein").Y.agg(n_test_pairs="size", n_test_pos="sum")
prot = te_p.join(tr_p, how="left").fillna({"n_train_pairs": 0, "n_train_pos": 0}).reset_index()
prot = pd.DataFrame({"protein_id": prot.Protein.map(pmap), "sequence": prot.Protein, "length": prot.Protein.str.len(),
                     "n_train_pairs": prot.n_train_pairs.astype(int), "n_train_pos": prot.n_train_pos.astype(int),
                     "n_test_pairs": prot.n_test_pairs.astype(int), "n_test_pos": prot.n_test_pos.astype(int)})

tr_d = df_train.groupby("SMILES").Y.agg(n_train_pairs="size", n_train_pos="sum")
te_d = df_test.groupby("SMILES").Y.agg(n_test_pairs="size")
drug = te_d.join(tr_d, how="left").fillna({"n_train_pairs": 0, "n_train_pos": 0}).reset_index()
drug = pd.DataFrame({"drug_id": drug.SMILES.map(dmap), "smiles": drug.SMILES,
                     "n_train_pairs": drug.n_train_pairs.astype(int), "n_train_pos": drug.n_train_pos.astype(int),
                     "n_test_pairs": drug.n_test_pairs.astype(int)})

assert set(per_pair.protein_id) == set(prot.protein_id) and prot.protein_id.is_unique
assert set(per_pair.drug_id) == set(drug.drug_id) and drug.drug_id.is_unique

per_pair.to_csv(os.path.join(arm_dir, "per_pair.csv"), index=False, float_format="%.10g")
prot.sort_values("protein_id").to_csv(os.path.join(arm_dir, "proteins.csv"), index=False)
drug.sort_values("drug_id").to_csv(os.path.join(arm_dir, "drugs.csv"), index=False)

meta["row_counts"] = {"per_pair": len(per_pair), "proteins": len(prot), "drugs": len(drug),
                      "test_pairs_in_split": len(df_test), "train_pairs_in_split": len(df_train)}
meta["id_scheme"] = ("reused result/failure_analysis/ids_*.csv (D####/P####)" if args.dataset == "biosnap"
                     else "new BDD#####/BDP##### assigned in sorted string order over train+val+test")
meta["train_counts_source"] = "this arm's datasets/<dataset>/random/train.csv only (val excluded)"
with open(os.path.join(arm_dir, "run_meta.json"), "w") as fh:
    json.dump(meta, fh, indent=2)

for f in ("per_pair.csv", "proteins.csv", "drugs.csv", "run_meta.json"):
    p = os.path.join(arm_dir, f)
    n = sum(1 for _ in open(p)) - 1 if f.endswith(".csv") else "-"
    print(f"WROTE {p}  rows={n}")
