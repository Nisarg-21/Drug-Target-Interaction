"""Inference-only rescoring of one arm on its own TEST split (arms C, D, G, H).

variant residual : ablation-residual-v2 code, ABLATION.FUSION_RESIDUAL=True, ESM-2 650M (cached).
variant esmif1   : 3d-protein-v1 code, PROTEIN.USE_3D=True, no residual (branch has no
                   residual code or ABLATION section), ESM-IF1 / ESM-2-fallback cached features.

No training, no weight changes. model.eval() + torch.no_grad() for every forward.
Checkpoint opened read-only. Shared caches are read-only; any ESM-2 / ChemBERTa miss is
computed and written ONLY under result/failure_analysis_random/_cache/. The ESM-IF1 cache
is never written (Protein3DEncoder only reads); a miss there aborts.
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import platform
import re
import sys
import types

ROOT = "/home/dmlab/nisarg/CMA-DTI"
OUT_ROOT = os.path.join(ROOT, "result/failure_analysis_random")
VARIANTS = {
    "residual": {"src": os.path.join(OUT_ROOT, "_src/ablation-residual-v2"),
                 "branch": "ablation-residual-v2", "commit": "6ad3640"},
    "esmif1": {"src": os.path.join(OUT_ROOT, "_src/3d-protein-v1"),
               "branch": "3d-protein-v1", "commit": "7d7cf70"},
}
VRAM_CAP_MIB = 10240
MIN_FREE_MIB = 8192
SEED = 42
BATCH_SIZE = 16
ESM_PATH = "facebook/esm2_t33_650M_UR50D"
CHEMBERTA_PATH = os.path.join(ROOT, "chemberta_model")
ESMIF1_CACHE = os.path.join(ROOT, "cache/esmif1")

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)
ap.add_argument("--variant", required=True, choices=list(VARIANTS))
ap.add_argument("--dataset", required=True, choices=["biosnap", "bindingdb"])
ap.add_argument("--split", required=True, choices=["random", "cold_protein", "cold_drug"])
ap.add_argument("--ckpt", required=True)
ap.add_argument("--log", required=True)
ap.add_argument("--expected_auroc", required=True, type=float)   # value the user quoted
args = ap.parse_args()
V = VARIANTS[args.variant]
SRC = V["src"]

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, SRC)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

# ---- VRAM guard + cap ------------------------------------------------------------------------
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

assert os.path.abspath(M.__file__).startswith(SRC), f"models imported from wrong tree: {M.__file__}"
set_seed(SEED)

# ---- data (read-only, from the tree training read) -------------------------------------------
dpath = os.path.join(ROOT, f"datasets/{args.dataset}/{args.split}")
df_test = pd.read_csv(os.path.join(dpath, "test.csv"))
df_train = pd.read_csv(os.path.join(dpath, "train.csv"))

# ---- ESM-IF1 structure status, per protein, from the records the checkpoint consumed ---------
structure = None
if args.variant == "esmif1":
    def has_structure(seq):
        p = os.path.join(ESMIF1_CACHE, f"{hashlib.md5(seq.encode('utf-8')).hexdigest()}.pt")
        if not os.path.exists(p):
            sys.exit(f"ABORT ARM: no cache/esmif1 record for protein len {len(seq)} md5 {os.path.basename(p)}")
        rec = torch.load(p, map_location="cpu", weights_only=True)
        flag = int(rec["has_structure"])
        assert flag in (0, 1) and rec["features"].shape[-1] == (512 if flag else 1280)
        return flag

    test_prots = pd.unique(df_test.Protein)
    train_prots = pd.unique(df_train.Protein)
    status = {s: has_structure(s) for s in set(test_prots) | set(train_prots)}
    structure = {}
    for name, prots in (("test", test_prots), ("train", train_prots)):
        n_if1 = sum(status[s] for s in prots)
        structure[name] = {"proteins_total": int(len(prots)), "esmif1": int(n_if1),
                           "esm2_fallback": int(len(prots) - n_if1)}
        print(f"STRUCTURE COVERAGE [{args.arm}] {name}: total {len(prots)}  esmif1 {n_if1}  "
              f"esm2_fallback {len(prots) - n_if1}")
    newest = max(os.path.getmtime(p) for p in glob.glob(os.path.join(ESMIF1_CACHE, "*.pt")))


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- read-through cache for the frozen ESM-2 / ChemBERTa encoders ----------------------------
cache_stats = {}


def make_cached_encode(shared_dir, private_dir, name):
    os.makedirs(private_dir, exist_ok=True)
    cache_stats[name] = {"shared_hits": 0, "private_hits": 0, "computed": 0}

    def _encode(sequences, encode_one, dev):
        records = []
        for s in sequences:
            key = hashlib.md5(s.encode("utf-8")).hexdigest()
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


chem_enc = make_cached_encode(os.path.join(ROOT, "cache/chemberta"), os.path.join(OUT_ROOT, "_cache/chemberta"), "chemberta")
esm_enc = make_cached_encode(os.path.join(ROOT, "cache/esm"), os.path.join(OUT_ROOT, "_cache/esm"), "esm")

# ---- config, checked against the training log ------------------------------------------------
cfg = get_cfg_defaults()
cfg.merge_from_file(os.path.join(SRC, "configs/CMA.yaml"))
if args.variant == "residual":
    cfg.merge_from_list(["ABLATION.FUSION_RESIDUAL", True])
    assert cfg.ABLATION.FUSION_RESIDUAL is True
else:
    cfg.merge_from_list(["PROTEIN.USE_3D", True])
    assert "ABLATION" not in cfg, "3d-protein-v1 is expected to have no ABLATION section"
assert cfg.SOLVER.SEED == SEED and cfg.SOLVER.USE_CACHE is True

log_text = open(args.log, errors="replace").read()
hp_line = re.search(r"^Hyperparameters: (\{.*\})$", log_text, re.M).group(1)
logged_cfg = eval(hp_line, {"__builtins__": {}}, {"CfgNode": dict})   # literal dict printed by main.py
ours = json.loads(json.dumps(cfg))
assert set(logged_cfg) == set(ours), f"config sections differ: {set(logged_cfg) ^ set(ours)}"
for sec in logged_cfg:
    assert set(logged_cfg[sec]) == set(ours[sec]), f"keys differ in {sec}"
    for k, v in logged_cfg[sec].items():
        if (sec, k) == ("RESULT", "OUTPUT_DIR"):
            continue
        assert ours[sec][k] == v, f"config mismatch vs log: {sec}.{k} ours={ours[sec][k]} log={v}"
logged_auroc = float(re.findall(r"Test at Best Model of Epoch \d+ .*? AUROC ([0-9.]+)", log_text)[-1])
assert round(logged_auroc, 6) == round(args.expected_auroc, 6), \
    f"logged AUROC {logged_auroc} != quoted {args.expected_auroc}"
print(f"config matches training log; logged test AUROC {logged_auroc}")

# ---- model + strict load ---------------------------------------------------------------------
model = CMA(protbert_model_path=ESM_PATH, chemberta_model_path=CHEMBERTA_PATH, device=device, **cfg).to(device)
M._encode_with_cache = None   # nothing may fall through to the shared-writing helper
model.chemberta_encoder.use_cache = True
model.chemberta_encoder.forward = types.MethodType(
    lambda self, smiles: chem_enc(smiles, self._encode_one, self.model.device), model.chemberta_encoder)

if args.variant == "residual":
    assert model.use_fusion_residual and hasattr(model, "fusion_residual_norm"), "residual layer not constructed"
    model.protein_extractor.use_cache = True
    model.protein_extractor.forward = types.MethodType(
        lambda self, seqs: esm_enc(seqs, self._encode_one, self.model.device), model.protein_extractor)
    protein_encoder_desc = f"ESM-2 650M ({ESM_PATH}), 1280-dim, cached features"
else:
    from protein_3d import Protein3DEncoder
    assert isinstance(model.protein_extractor, Protein3DEncoder)
    assert not hasattr(model, "fusion_residual_norm") and not getattr(model, "use_fusion_residual", False)
    model.protein_extractor.cache_dir = ESMIF1_CACHE           # shared, read-only (encoder never writes)
    protein_encoder_desc = ("ESM-IF1 esm_if1_gvp4_t16_142M_UR50 on AlphaFold DB structures (512-dim, "
                            "learned proj_if1 -> 1280); ESM-2 650M 1280-dim features via Identity for "
                            "proteins without a usable structure; all read from cache/esmif1")

with open(args.ckpt, "rb") as fh:
    state = torch.load(fh, map_location="cpu", weights_only=True)
res = model.load_state_dict(state, strict=True)
missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
assert not missing and not unexpected, f"ABORT: missing={missing} unexpected={unexpected}"
n_ckpt_keys = len(state)
del state
print(f"strict load OK: {n_ckpt_keys} keys, 0 missing, 0 unexpected")

model.eval()
assert not any(m.training for m in model.modules()), "some module still in training mode"

# ---- inference -------------------------------------------------------------------------------
loader = DataLoader(DTIDataset(df_test.index.values, df_test), batch_size=BATCH_SIZE, shuffle=False,
                    drop_last=False, num_workers=0, collate_fn=graph_collate_func)
logits, labels = [], []
with torch.no_grad():
    for i, (v_d, smiles, prots, y) in enumerate(loader):
        score, _att = model(v_d.to(device), smiles, prots, mode="eval")
        logits.append(score.squeeze(1).double().cpu())
        labels.append(y.double())
        if i % 100 == 0:
            print(f"batch {i}/{len(loader)}", flush=True)
logits = torch.cat(logits).numpy()
y_true = torch.cat(labels).numpy()
prob = 1.0 / (1.0 + np.exp(-logits))
assert len(logits) == len(df_test)
assert np.array_equal(y_true, df_test.Y.to_numpy(dtype=float))

gate_auroc = float(roc_auc_score(y_true, prob))
gate_pass = round(gate_auroc, 4) == round(logged_auroc, 4)
print(f"SANITY GATE [{args.arm}]: rescored AUROC {gate_auroc:.6f} vs logged {logged_auroc:.6f} "
      f"(|diff| {abs(gate_auroc - logged_auroc):.2e}) -> {'PASS' if gate_pass else 'FAIL'}")

arm_dir = os.path.join(OUT_ROOT, args.arm)
os.makedirs(arm_dir, exist_ok=True)

sha = hashlib.sha256()
with open(args.ckpt, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 24), b""):
        sha.update(chunk)

meta = {
    "arm": args.arm, "dataset": args.dataset, "split": args.split,
    "generated": datetime.datetime.now().isoformat(timespec="seconds"),
    "checkpoint_path": args.ckpt, "checkpoint_sha256": sha.hexdigest(), "checkpoint_keys": n_ckpt_keys,
    "strict_load": {"strict": True, "missing_keys": missing, "unexpected_keys": unexpected},
    "source_code": {"branch": V["branch"], "commit": V["commit"], "exported_to": SRC, "method": "git archive"},
    "training_log": args.log,
    "config_dump": json.loads(json.dumps(cfg)),
    "config_matches_training_log": True,
    "ablation_flags": (dict(cfg.ABLATION) if "ABLATION" in cfg else
                       {"FUSION_RESIDUAL": False,
                        "note": "3d-protein-v1 has no ABLATION config section and no residual code; "
                                "residual is absent by construction (no fusion_residual_norm module or keys)"}),
    "model_has_fusion_residual": bool(hasattr(model, "fusion_residual_norm")),
    "protein_use_3d": bool(cfg.PROTEIN.get("USE_3D", False)),
    "protein_encoder": protein_encoder_desc,
    "chemberta_path": CHEMBERTA_PATH,
    "seed": SEED, "batch_size": BATCH_SIZE, "model_eval": True, "no_grad": True,
    "versions": {"python": platform.python_version(), "torch": torch.__version__, "dgl": dgl.__version__,
                 "dgllife": dgllife.__version__, "transformers": transformers.__version__,
                 "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
                 "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)},
    "vram": {"cap_mib": VRAM_CAP_MIB, "cap_fraction": cap_fraction, "total_mib": round(total_mib),
             "free_at_start_mib": round(free_mib),
             "peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 2**20),
             "peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / 2**20)},
    "embedding_cache": {"shared_dirs_read_only": [os.path.join(ROOT, "cache/chemberta")] +
                        ([os.path.join(ROOT, "cache/esm")] if args.variant == "residual" else [ESMIF1_CACHE]),
                        "private_dir": os.path.join(OUT_ROOT, "_cache"), "stats_per_lookup": cache_stats},
    "dataset_files_md5": {s: md5_file(os.path.join(dpath, f"{s}.csv")) for s in ("train", "val", "test")},
    "sanity_gate": {"rescored_test_auroc": gate_auroc, "logged_test_auroc": logged_auroc,
                    "abs_diff": abs(gate_auroc - logged_auroc), "match_4dp": gate_pass},
    "notes": "logit = model forward output; prob = sigmoid(logit). No calibration, no transform, no threshold.",
}
if args.variant == "esmif1":
    meta["structure_coverage"] = {
        "source_of_truth": "has_structure flag in cache/esmif1/<md5(sequence)>.pt, i.e. the records the checkpoint consumed",
        "test": structure["test"], "train": structure["train"],
        "structure_set": {
            "id": "alphafold_data (AlphaFold DB download 2026-09-23) -> cache/esmif1 precompute 2026-09-24",
            "selection_files": {
                "alphafold_data/usable_structures.json": md5_file(os.path.join(ROOT, "alphafold_data/usable_structures.json")),
                "alphafold_data/fallback_list.json": md5_file(os.path.join(ROOT, "alphafold_data/fallback_list.json"))},
            "precompute_report": {"path": "cache/esmif1_report.txt",
                                  "md5": md5_file(os.path.join(ROOT, "cache/esmif1_report.txt")),
                                  "generated": "2026-09-24 23:29:59", "esmif1_records": 3610, "esm2_fallback_records": 405},
            "precompute_code": "precompute_protein_3d.py at 3d-protein-v1 (commit 7f9de35 introduced it)",
            "cache_esmif1_newest_record_mtime": datetime.datetime.fromtimestamp(newest).isoformat(timespec="seconds"),
            "alphafold_recovered_used": False,
            "alphafold_recovered_note": "alphafold_recovered/ (2026-10-20) was NOT used: these checkpoints were trained "
                                        "2026-09-25/26 on cache/esmif1, which predates it and was not regenerated.",
        },
    }
    meta["esmif1_proteins_without_alphafold_structure"] = {"test": structure["test"]["esm2_fallback"],
                                                           "train": structure["train"]["esm2_fallback"]}
else:
    meta["structure_coverage"] = None
    meta["esmif1_proteins_without_alphafold_structure"] = None

if not gate_pass:
    with open(os.path.join(arm_dir, "gate_failed_run_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    sys.exit("ABORT ARM: sanity gate failed; no CSVs written")

# ---- ids + output files ----------------------------------------------------------------------
dmap = pd.read_csv(os.path.join(OUT_ROOT, f"_ids/{args.dataset}_drug_ids.csv")).set_index("smiles").drug_id
pmap = pd.read_csv(os.path.join(OUT_ROOT, f"_ids/{args.dataset}_protein_ids.csv")).set_index("sequence").protein_id
if args.dataset == "biosnap":   # the _ids map is the random-split subset; G/H need the full existing map
    full_d = pd.read_csv(os.path.join(ROOT, "result/failure_analysis/ids_drug.csv")).set_index("smiles").drug_id
    full_p = pd.read_csv(os.path.join(ROOT, "result/failure_analysis/ids_protein.csv")).set_index("sequence").protein_id
    assert all(full_d[k] == v for k, v in dmap.items()) and all(full_p[k] == v for k, v in pmap.items())
    dmap, pmap = full_d, full_p
need_d = set(df_test.SMILES) | set(df_train.SMILES)
need_p = set(df_test.Protein) | set(df_train.Protein)
miss_d, miss_p = need_d - set(dmap.index), need_p - set(pmap.index)
if miss_d or miss_p:
    sys.exit(f"ABORT ARM: id map does not cover {len(miss_d)} drugs / {len(miss_p)} proteins")
print(f"id map covers all {len(need_d)} drugs and {len(need_p)} proteins in train+test")

per_pair = pd.DataFrame({"arm": args.arm, "drug_id": df_test.SMILES.map(dmap), "protein_id": df_test.Protein.map(pmap),
                         "y_true": df_test.Y.astype(int), "logit": logits, "prob": prob})

tr_p = df_train.groupby("Protein").Y.agg(n_train_pairs="size", n_train_pos="sum")
te_p = df_test.groupby("Protein").Y.agg(n_test_pairs="size", n_test_pos="sum")
prot = te_p.join(tr_p, how="left").fillna({"n_train_pairs": 0, "n_train_pos": 0}).reset_index()
prot = pd.DataFrame({"protein_id": prot.Protein.map(pmap), "sequence": prot.Protein, "length": prot.Protein.str.len(),
                     "n_train_pairs": prot.n_train_pairs.astype(int), "n_train_pos": prot.n_train_pos.astype(int),
                     "n_test_pairs": prot.n_test_pairs.astype(int), "n_test_pos": prot.n_test_pos.astype(int),
                     "protein_encoder_used": (prot.Protein.map(lambda s: "esmif1" if status[s] else "esm2_fallback")
                                              if args.variant == "esmif1" else "")})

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
                     else "BDD#####/BDP##### from _ids/bindingdb_*_ids.csv (sorted string order over random train+val+test)")
meta["train_counts_source"] = f"this arm's datasets/{args.dataset}/{args.split}/train.csv only (val excluded)"
with open(os.path.join(arm_dir, "run_meta.json"), "w") as fh:
    json.dump(meta, fh, indent=2)

for f in ("per_pair.csv", "proteins.csv", "drugs.csv", "run_meta.json"):
    p = os.path.join(arm_dir, f)
    n = sum(1 for _ in open(p)) - 1 if f.endswith(".csv") else "-"
    print(f"WROTE {p}  rows={n}")
