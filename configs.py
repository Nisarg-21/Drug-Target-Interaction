from yacs.config import CfgNode as CN

_C = CN()

_C.DRUG = CN()
_C.DRUG.NODE_IN_FEATS = 75

_C.DRUG.PADDING = True

_C.DRUG.HIDDEN_LAYERS = [128, 128, 1280]
_C.DRUG.NODE_IN_EMBEDDING = 128
_C.DRUG.MAX_NODES = 290

_C.PROTEIN = CN()
# iter1 - DEAD CODE (CO-07): NUM_FILTERS/KERNEL_SIZE/EMBEDDING_DIM/PADDING are CNN-era, unused, kept intentionally
_C.PROTEIN.NUM_FILTERS = [128, 128, 128]
_C.PROTEIN.KERNEL_SIZE = [3, 6, 9]
_C.PROTEIN.EMBEDDING_DIM = 128
_C.PROTEIN.PADDING = True
_C.PROTEIN.ESM_FEATURE_DIM = 1280
# iter4 - 3D-04: swap the protein encoder for the cache-backed Protein3DEncoder
# (ESM-IF1 structure embeddings, with an ESM-2 fallback for proteins that have no
# usable AlphaFold model). False keeps the ESM-2 baseline path unchanged. Both
# encoders emit ESM_FEATURE_DIM (1280), so nothing downstream resizes.
_C.PROTEIN.USE_3D = False
# iter4 - 3D-05: which protein encoder to build.
#   esm2    ESM-2 650M per-residue embeddings (the baseline)
#   esmif1  cache-backed Protein3DEncoder (ESM-IF1 structures + ESM-2 fallback)
#   saprot  cache-backed SaProt over Foldseek 3Di tokens (encoders/saprot.py)
# Defaults to esm2 so existing runs are unchanged. USE_3D above is still honoured
# when ENCODER is left at its default, so configs written before this flag
# existed keep selecting esmif1.
_C.PROTEIN.ENCODER = "esm2"
# SaProt cache directory, repo-relative unless absolute. cache/saprot is the full-3Di
# arm; cache/saprot_masked (precompute_saprot.py --mask-all) is the sequence-only arm.
_C.PROTEIN.SAPROT_CACHE_DIR = "cache/saprot"
# iter7 S-01: the two arms of the structure ablation. Both caches are keyed by
# md5(raw sequence), so the ONLY thing separating the arms is which directory is
# read - point the masked arm at the full cache and it silently trains on 3Di
# embeddings while reporting itself as the sequence-only control. main.py calls
# encoders.saprot.verify_cache_arms() at startup to reject that, and to prove the
# two caches hold different numbers for a protein that has real 3Di.
_C.PROTEIN.SAPROT_FULL_CACHE_DIR = "cache/saprot"
_C.PROTEIN.SAPROT_MASKED_CACHE_DIR = "cache/saprot_masked"
# iter7 S-02: Foldseek 3Di output, used only to annotate the per-pair test CSV with
# each target's structure coverage. Missing file -> the column is written empty.
_C.PROTEIN.SAPROT_SEQUENCES = "cache/saprot_sequences.json"

_C.BCN = CN()
_C.BCN.HEADS = 8
_C.BCN.DROPOUT = 0.2

_C.DECODER = CN()
_C.DECODER.NAME = "MLP"
_C.DECODER.IN_DIM = 1280  # iter1 - DEAD CODE (CO-07): unused, kept intentionally (decoder sizes itself from ESM_FEATURE_DIM)
_C.DECODER.HIDDEN_DIM = 512
_C.DECODER.OUT_DIM = 128
_C.DECODER.BINARY = 1

_C.SOLVER = CN()
_C.SOLVER.MAX_EPOCH = 100
_C.SOLVER.BATCH_SIZE = 64
_C.SOLVER.NUM_WORKERS = 0
_C.SOLVER.LR = 5e-5
_C.SOLVER.DA_LR = 1e-3
_C.SOLVER.SEED = 2048
# feature-cache: reuse on-disk embeddings for the frozen ESM-2 / ChemBERTa encoders
# (cache/esm/, cache/chemberta/). False keeps the original recompute-every-batch path.
_C.SOLVER.USE_CACHE = False

_C.RESULT = CN()
_C.RESULT.OUTPUT_DIR = "./result"
_C.RESULT.SAVE_MODEL = False

_C.DA = CN()
_C.DA.TASK = False
_C.DA.METHOD = "CDAN"
_C.DA.USE = False
_C.DA.INIT_EPOCH = 10
_C.DA.LAMB_DA = 1
_C.DA.RANDOM_LAYER = False
_C.DA.ORIGINAL_RANDOM = False
# iter1 - FIXED (C-10): was None, which reached nn.Linear(out_features=None) and
# Discriminator(input_size=None) whenever DA.RANDOM_LAYER was enabled.
_C.DA.RANDOM_DIM = 256
_C.DA.USE_ENTROPY = True

# ablation-rank-loss: within-protein ranking loss trained alongside BCE. Each optimiser step
# takes one batch from the normal random loader (BCE) and one from a protein-grouped loader
# (BCE + LAMBDA * ranking), accumulating gradients into a single step. USE = False builds no
# grouped loader and leaves the baseline training path untouched.
_C.RANK = CN()
_C.RANK.USE = False           # master switch
_C.RANK.LAMBDA = 0.2          # weight on the ranking term
_C.RANK.PROTEINS_PER_BATCH = 4
_C.RANK.DRUGS_PER_PROTEIN = 8
_C.RANK.LOSS = "pairwise"     # "pairwise" or "listwise"
_C.RANK.TEMPERATURE = 1.0     # only used by listwise

# iter7 S-04: ligand-only control. Every pair's Protein string is replaced - in train,
# val AND test - by one fixed sequence, so no target identity reaches the model while the
# architecture, parameter count and dataloader stay byte-for-byte the baseline's. What the
# arm measures is therefore the ligand bias alone: how far a model gets from the drug and
# the label prior, with the protein branch present but carrying no information.
#
# Rejected alternatives:
#   zeroing v_p   - makes every key identical, so softmax attention over them is uniform
#                   and the pooled vector is a constant: the DRUG signal disappears too
#                   and the arm degenerates to predicting the prior (AUROC 0.5 by
#                   construction), which measures nothing.
#   skipping bcn  - conceptually cleanest ("no protein branch") but deletes the four
#                   attention projections, so it is a smaller model and no longer an
#                   apples-to-apples capacity comparison.
# The fixed sequence must exist in every feature cache, so it is named by protein_index
# into <data>/full.csv (1 = first appearance) rather than written out literally.
_C.ABLATION = CN()
_C.ABLATION.LIGAND_ONLY = False
_C.ABLATION.LIGAND_ONLY_PROTEIN_INDEX = 1

_C.COMET = CN()
_C.COMET.WORKSPACE = "pz-white"
_C.COMET.PROJECT_NAME = "CMA"
_C.COMET.USE = False
_C.COMET.TAG = None


def get_cfg_defaults():
    return _C.clone()