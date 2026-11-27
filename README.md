# CMA-DTI — Cross-Modal Attention for Drug–Target Interaction

**DH307 course project (Autumn 2026).** Final state tagged `v1.0-dh307`.

CMA-DTI predicts whether a drug–target pair interacts. A molecule is encoded twice — as a
graph (GCN over atoms) and as a token sequence (ChemBERTa) — and the two views are fused by
cross-attention; the target is encoded by a frozen protein language model (ESM-2 650M by
default, optionally SaProt over Foldseek 3Di structure tokens, or ESM-IF1 structure
embeddings), and the fused drug representation attends over the per-residue protein
representation before an MLP head emits one logit. Both encoders are frozen, so only ~12.3 M
of 707 M parameters train. The project ran on BindingDB and BioSNAP under random, cold-drug,
cold-protein and a new homology-aware protein-cluster split, with ablations on pooling,
residual connections, drug and protein 3D structure, drug fusion and a within-target ranking
loss. Its most useful negative result is that the apparent benefit of structure-aware protein
encoding does not survive a split that removes homologues between train and test.

---

## 1. Setup

Hardware and software this was developed and run on:

| | |
|---|---|
| GPU | NVIDIA RTX PRO 4500 Blackwell (32 GB), compute capability **sm_120**, driver 580.178.04 |
| CUDA | 12.8 |
| PyTorch | `2.12.0.dev20260408+cu128` (**cu128 nightly** — required for sm_120) |
| Python | 3.12.3 |
| Key packages | `dgl 2.5.0+cu124`, `transformers 5.16.1`, `yacs 0.1.8` |

Blackwell sm_120 is not covered by stable PyTorch wheels built for older architectures, so the
cu128 **nightly** is not optional — a stable cu121/cu124 build will either refuse the device or
fall back to a slow path.

```bash
git clone https://github.com/Nisarg-21/Drug-Target-Interaction.git
cd Drug-Target-Interaction

python3.12 -m venv cmadti_env
source cmadti_env/bin/activate

# PyTorch nightly for CUDA 12.8 (sm_120)
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128

# DGL (graph encoder) — match the CUDA build to your driver
pip install dgl -f https://data.dgl.ai/wheels/cu124/repo.html

pip install transformers yacs pandas numpy scikit-learn scipy prettytable tqdm rdkit
# optional, for the SaProt arm's precompute only
pip install -r requirements-saprot.txt
```

### Encoder weights (not in this repo)

Download once into the repo root; both are frozen and never updated by training:

```bash
# ESM-2 650M  -> ./esm2_model/
huggingface-cli download facebook/esm2_t33_650M_UR50D --local-dir esm2_model
# ChemBERTa   -> ./chemberta_model/
huggingface-cli download seyonec/ChemBERTa-zinc-base-v1 --local-dir chemberta_model
```

`--esm_path` also accepts the bare HF id (`facebook/esm2_t33_650M_UR50D`); the local directory
just avoids a network round-trip. The two are byte-identical.

### Trained checkpoints

**Checkpoint download link: _(to be added — not yet uploaded)_**

Checkpoints are deliberately absent from git: 45 of them exceed 50 MB and together come to
~73 GB. Every reported number is reproducible from the commands in §2 without them.

---

## 2. Reproducing a run

Everything is driven by `main.py` with `configs/CMA.yaml` plus trailing `KEY VALUE` overrides.

```bash
source cmadti_env/bin/activate

python main.py --cfg configs/CMA.yaml \
    --data bindingdb --split random \
    --esm_path ./esm2_model --chemberta_path ./chemberta_model \
    --output_dir result/bindingdb_random/seed42 \
    SOLVER.SEED 42 PROTEIN.ENCODER esm2
```

- `--data` — `bindingdb` | `biosnap`
- `--split` — `random` | `cold_drug` | `cold_protein` | `protein_cluster` | `cluster`
  (`cluster` is DrugBAN's cross-domain setting and needs `DA.TASK True`; it is *not* the
  homology split)
- `PROTEIN.ENCODER` — `esm2` | `saprot` | `esmif1`
- Default config: 100 epochs, batch 64, Adam lr 5e-5, `DECODER.BINARY 1`, `SOLVER.USE_CACHE
  True`, domain adaptation **off** (`DA.USE False`, `DA.TASK False`).

**Seeds.** The three seeds used throughout are **42, 43, 44**. `SOLVER.SEED` sets it; the
checkpoint is selected on **validation AUROC** (`trainer.py`, `if auroc >= self.best_auroc`),
never on validation loss.

**Output directory.** Results land in `./result/<data>_<split>/seed<N>/`. Note the mechanics:
`main.py` appends `seed<N>` automatically only when `--num_runs > 1`. For a single run pass the
full path yourself, as above; for a three-seed sweep in one process use

```bash
python main.py --cfg configs/CMA.yaml --data bindingdb --split random \
    --esm_path ./esm2_model --chemberta_path ./chemberta_model \
    --num_runs 3 --start_seed 42
# -> result/bindingdb_random/seed42, .../seed43, .../seed44
```

Each run directory contains `result_metrics.pt`, `{train,valid,test}_markdowntable.txt`,
`test_predictions.csv` (per-pair: ids, label, score, structure coverage) and
`run_provenance.json` (command, commit, branch, dirty flag, seed, device, resolved config).

### Regenerating the protein-cluster split

The `datasets/bindingdb/protein_cluster/*.csv` files are **not committed** (37 MB, and exactly
reproducible). Rebuild them byte-identically with MMseqs2 **18.8cc5c**:

```bash
python scripts/make_cluster_split.py --mmseqs /path/to/mmseqs --threads 32
# defaults: --min-seq-id 0.4 -c 0.8 --cov-mode 0 --seed 42 --max-residues 510
```

Groups are the union, by union-find, of MMseqs2 clusters and sets of proteins sharing their
first 510 residues (510 = the tokenizers' `max_length=512` minus `<cls>`/`<eos>`, i.e. what the
model actually sees). Whole groups go to one partition, targeting 70/10/20 of *pairs*. The
committed `split_assignments.csv` and `split_report.txt` record the result: 1,274 groups,
69.37/9.37/21.26 % of pairs, 82 test targets with ≥5 positives and ≥5 negatives (117 at ≥3/≥3),
and a leak check that exits non-zero if any truncated-sequence group spans partitions.

### Other precompute

```bash
python scripts/fetch_alphafold.py          # UniProt mapping + AlphaFold DB v6 structures
python scripts/recover_alphafold.py        # second pass, exact-sequence matches only
python scripts/run_foldseek.py --foldseek tools/foldseek/bin/foldseek   # 3Di tokens
python scripts/precompute_saprot.py                                     # full-3Di cache
python scripts/precompute_saprot.py --mask-all --cache-dir cache/saprot_masked  # control
```

Provenance for the two SaProt caches is recorded in `cache/saprot_provenance.json` and
`cache/saprot_masked_provenance.json` (checkpoint, structure source, Foldseek version, masking,
coverage 2292 of 2623, dates).

---

## 3. Branches

| Branch | What it changes |
|---|---|
| `main` | Final state. Full pipeline with every merged fix; README and `v1.0-dh307` live here. |
| `audit-fixes` | Correctness fixes from the first two review passes: seed actually honoured, output dirs namespaced per dataset/split, CDAN domain head sized correctly, threshold chosen on validation rather than test, sensitivity/specificity un-transposed, prevalence-aware precision. |
| `mask-fix` | Single fix, identical content to `audit-fixes`: the GCN node mask was all-ones, so pooling averaged ~275 padding rows alongside real atoms. |
| `ablation-attn-pooling-v2` | Learned attention pooling in place of uniform mean pooling over drug nodes. |
| `ablation-residual-v2` | Projected-GCN residual connection plus LayerNorm on the fusion output. |
| `3d-protein-v1` | Protein 3D: ESM-IF1 structure embeddings (512→1280 learned projection) behind `PROTEIN.USE_3D`, with an ESM-2 fallback for targets lacking a usable AlphaFold model. |
| `3d-drug-v1` | Drug 3D: cache-backed Uni-Mol per-atom embeddings behind `DRUG.USE_3D`. |
| `3d-saprot` | SaProt over Foldseek 3Di tokens as the protein encoder, with the full-3Di vs 3Di-masked ablation and structure-subset re-scoring. |
| `drug-unimol-gated` | Gated fusion of GCN and Uni-Mol drug features (`DRUG.FUSION`), vs a ChemBERTa-only baseline. |
| `ablation-rank-loss` | Within-target ranking loss (pairwise and listwise) alongside BCE behind `RANK.USE`, plus the protein-cluster split, the SaProt cache guard and the per-pair prediction dump. Merged into `main`. |

---

## 4. Results

All numbers below are read from `result_metrics.pt` / `*_markdowntable.txt` in this repo.
Blank cells mean the run does not exist. Test-set AUROC / AUPRC / F1 at the best-validation
epoch, seed 42 unless stated.

### 4.1 Protein encoder comparison

| Dataset | Split | ESM-2 | SaProt (real 3Di) | SaProt (3Di masked) |
|---|---|---|---|---|
| BindingDB | random | 0.9482 / 0.9248 / 0.8718 | 0.9484 / 0.9296 / 0.8647 | 0.9489 / 0.9330 / 0.8694 |
| BindingDB | cold-drug | 0.9360 / 0.9095 / 0.8549 | 0.9324 / 0.9003 / 0.8435 | 0.9331 / 0.8925 / 0.8479 |
| BindingDB | cold-protein | 0.6810 / 0.6030 / 0.6449 | 0.6164 / 0.5756 / 0.6045 | 0.6989 / 0.6327 / 0.6614 |
| BioSNAP | random | 0.9108 / 0.9087 / 0.8475 | 0.9123 / 0.9119 / 0.8383 | 0.9177 / 0.9202 / 0.8471 |
| BioSNAP | cold-drug | 0.8732 / 0.8808 / 0.7854 | 0.8757 / 0.8829 / 0.7833 | 0.8763 / 0.8766 / 0.7911 |
| BioSNAP | cold-protein | 0.8591 / 0.8738 / 0.7912 | 0.8538 / 0.8741 / 0.7795 | 0.8658 / 0.8796 / 0.7906 |

Masking the 3Di channel never hurts and usually helps slightly, so on these splits SaProt's
structural input is not contributing.

### 4.2 Architecture ablations

| Dataset | Split | Baseline | Attention pooling | GCN residual + LN | ESM-IF1 3D protein |
|---|---|---|---|---|---|
| BindingDB | random | 0.9477 / 0.9244 / 0.8705 | 0.9463 / 0.9274 / 0.8670 | 0.9598 / 0.9450 / 0.8869 | 0.9499 / 0.9328 / 0.8676 |
| BindingDB | cold-drug | | 0.9332 / 0.9023 / 0.8467 | 0.9536 / 0.9306 / 0.8746 | 0.9338 / 0.9085 / 0.8491 |
| BindingDB | cold-protein | | 0.7239 / 0.6721 / 0.6689 | 0.7180 / 0.5969 / 0.6801 ⚠ | 0.6937 / 0.6022 / 0.6588 |
| BioSNAP | random | 0.9099 / 0.9110 / 0.8422 | 0.9166 / 0.9200 / 0.8502 | 0.9275 / 0.9298 / 0.8616 | 0.9159 / 0.9160 / 0.8477 |
| BioSNAP | cold-drug | 0.8736 / 0.8785 / 0.7877 | 0.8642 / 0.8677 / 0.7881 | 0.8843 / 0.8860 / 0.8002 | 0.8711 / 0.8713 / 0.7916 |
| BioSNAP | cold-protein | 0.8482 / 0.8561 / 0.7728 | 0.8644 / 0.8758 / 0.7919 | 0.8673 / 0.8764 / 0.7960 | 0.8445 / 0.8605 / 0.7821 |

⚠ see Known issues.

### 4.3 Within-target ranking loss (BioSNAP)

| Split | ESM-2 baseline | + pairwise rank loss | + listwise rank loss |
|---|---|---|---|
| random | 0.9108 / 0.9087 / 0.8475 | 0.9087 / 0.9008 / 0.8433 | 0.9040 / 0.8898 / 0.8369 |
| cold-drug | 0.8732 / 0.8808 / 0.7854 | 0.8695 / 0.8711 / 0.7857 | 0.8736 / 0.8722 / 0.7932 |
| cold-protein | 0.8591 / 0.8738 / 0.7912 | 0.8512 / 0.8613 / 0.7724 | 0.8468 / 0.8451 / 0.7752 |

`RANK.LAMBDA 0.2`, `RANK.TEMPERATURE 1.0`. No improvement at this weight.

### 4.4 Homology-aware protein-cluster split (BindingDB)

Pooled over all 10,461 test pairs:

| Arm | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| SaProt (real 3Di) | 0.5183 / 0.4711 / 0.5893 | 0.5783 / 0.5021 / 0.6380 | 0.5836 / 0.5238 / 0.6321 |
| SaProt (3Di masked) | 0.5868 / 0.5090 / 0.6464 | 0.4718 / 0.4425 / 0.6022 | 0.5491 / 0.4955 / 0.6439 |
| ESM-2 | 0.5830 / 0.5086 / 0.6527 | 0.5339 / 0.5055 / 0.5899 | 0.6175 / 0.5351 / 0.6493 |
| Ligand-only control | 0.4062 / 0.4429 / 0.5787 | | |

Primary metric — mean within-target average precision over the 82 eligible targets (≥5
positives and ≥5 negatives), against a **random-ranking floor of 0.4871**:

| Arm | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| SaProt (real 3Di) | 0.5679 | 0.5753 | 0.5779 |
| SaProt (3Di masked) | 0.5795 | 0.5802 | 0.5826 |
| ESM-2 | 0.5933 | 0.5721 | 0.6126 |
| Ligand-only control | 0.5538 | | |

Paired per-target `SaProt(real) − SaProt(masked)`: −0.0116, −0.0048, −0.0046 (Wilcoxon
p = 0.44, 0.55, 0.87). Full tables including the ≥3/≥3 cutoff and the verified-structure
subset are in `result/wave_metrics_seed4*.txt` and
`result/bindingdb_protein_cluster/analysis/`.

Three things to read from this: every arm sits barely above the 0.4871 floor; a model shown a
single fixed protein for every pair reaches 0.5538, so most of the per-target signal is ligand
bias rather than protein understanding; and the structure contrast is indistinguishable from
zero at all three seeds, in both eligibility cutoffs. The protein-prior baseline that is
informative on cold-drug splits is **structurally undefined here** — no test target appears in
training, so the smoothed per-target prior collapses to the global training rate and pooled
AUROC is 0.5000 by arithmetic. A cold-drug protein-prior figure is not a comparable floor.

### 4.5 Pipeline regression check

Because §4.4 is a near-chance result, the pipeline was re-verified rather than trusted. On
2026-11-20 the October BioSNAP / random / ESM-2 / seed-42 run was repeated on the final code
(`5c1b179`):

| Metric | Re-run | October |
|---|---|---|
| AUROC | 0.9107702107576829 | 0.9107702107576829 |
| AUPRC | 0.9087344735496472 | 0.9087344735496472 |
| F1 | 0.8475062791532113 | 0.8475062791532113 |
| Best epoch | 33 | 33 |

**Bit-identical.** The pipeline did not regress, so the protein-cluster result is a property of
the split. Verdict in `result/pipeline_regression_check_2026-11-20.txt`; rerun it with
`scripts/repro_biosnap_esm2.sh`.

---

## 5. Known issues

1. **`residual_bindingdb_cold_protein` is broken and needs a re-run.** It stopped at **best
   epoch 2** with **AUROC 0.718**, while its sibling splits ran to epochs 93–95. The reported
   number reflects an almost untrained model, not the residual architecture, and should not be
   compared with the other cells in §4.2.
2. **BioSNAP cold splits are missing 7 rows each.** `datasets/biosnap/full.csv` has 27,464
   pairs, but `cold_drug` and `cold_protein` sum to 27,457 across train+val+test (−7). The
   BindingDB splits and BioSNAP `random` are complete. Those 7 pairs are dropped somewhere in
   `make_splits.py`; the effect is negligible but it is unexplained.
3. The protein-cluster validation fold is 29.7 % positive while test is 46.9 %. Checkpoint
   selection uses AUROC and is unaffected, but the operating threshold is chosen on validation
   by maximising F1, so threshold-dependent metrics (F1, accuracy, sensitivity, specificity) in
   §4.4 are poorly calibrated in absolute terms. Comparisons *between* arms remain valid since
   all arms share the split.
4. 331 of 2,623 BindingDB targets have no usable AlphaFold structure and are encoded
   sequence-only (all-`#` 3Di). 56 of them have a model at ≥95 % identity that the
   exact-sequence matcher deliberately rejected.
5. `result/result_metrics.pt` and the `*_markdowntable.txt` files at the top level of
   `result/` are a stray single-epoch run (AUROC 0.8232, best epoch 1) from before output
   directories were namespaced. It records no dataset or split, so it is excluded from every
   table above; it is kept only so the directory is not silently pruned.

---

## 6. Repository layout

```
main.py                  training entry point
models.py                CMA model, encoders, fusion, MLP head
trainer.py               training loop, checkpointing, per-pair test dump
dataloader.py            DTIDataset, collate, protein-grouped sampler
configs.py, configs/     yacs defaults and the YAML
encoders/saprot.py       SaProt encoder, cache-arm guard, structure coverage
protein_3d.py            ESM-IF1 cache-backed protein encoder
scripts/                 split construction, precompute, ablation queues, analysis
datasets/                BindingDB and BioSNAP pairs and splits
result/                  metrics, per-pair predictions, analysis tables
logs/                    queue and precompute logs
```

Not tracked, all regenerable: `cache/` (embeddings), `alphafold_data/` and
`alphafold_recovered/` (structures), `esm2_model/`, `chemberta_model/`, `tools/`,
`cmadti_env/`, checkpoints (`*.pt`, `*.pth`), the protein-cluster split CSVs, and the
per-epoch training logs.
