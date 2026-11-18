"""ablation-rank-loss self-test: `python main.py --self-test`.

CPU only, no dataset files, no encoder checkpoints. Checks:
  1. ProteinGroupedBatchSampler: never a single-label protein, never a duplicate pair within a
     protein's selection, size == min(n_pairs, DRUGS_PER_PROTEIN), excluded proteins never
     appear, every kept protein exactly once per pass, selection re-drawn every pass.
  2. Loader B end to end (DTIDataset + rank_collate_func): variable batch sizes collate, and
     protein ids / labels line up with the source rows.
  3. within_protein_ranking_loss: pairwise ~0.693 for equal scores, ~0 for a binder far above,
     grows as the order gets worse; single-label proteins skipped; pairwise and listwise finite
     (values and gradients) on extreme logits.
  4. Trainer.train_rank_epoch with a tiny stand-in model: one optimiser step per loader-A batch
     over variable-size loader-B batches, finite logged terms; flag-off Trainer keeps the
     baseline header; the test pass writes the per-pair CSV with the expected columns.
Returns 0 when everything passes, 1 otherwise.
"""
import math
import os
import tempfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

FAILURES = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILURES.append(msg)


def _synthetic_labels():
    """Protein layouts chosen to stress the sampler (K = 8 below)."""
    layout = {
        "only_pos": [1] * 6,             # excluded: positives only
        "only_neg": [0] * 9,             # excluded: negatives only
        "single": [1],                   # excluded: one pair
        "tiny": [1, 0],                  # 2 pairs < K: take both
        "small": [1, 0, 0, 1, 0],        # 5 pairs < K: take all
        "exact": [1, 0, 0, 0, 1, 0, 0, 0],                 # exactly K
        "one_pos_many_neg": [1] + [0] * 49,  # guarantee must find the lone positive
        "many_pos_one_neg": [1] * 49 + [0],  # ... and the lone negative
        "balanced": [1, 0] * 15,
    }
    for k in range(12):   # extra random proteins so there are several batches per pass
        rng = np.random.default_rng(100 + k)
        n = int(rng.integers(2, 20))
        y = rng.integers(0, 2, size=n)
        y[0], y[1] = 1, 0
        layout[f"rand{k}"] = y.tolist()
    keys, labels = [], []
    for key, ys in layout.items():
        keys += [key] * len(ys)
        labels += list(ys)
    # interleave rows so a protein's pairs are not contiguous
    perm = np.random.default_rng(0).permutation(len(keys))
    return np.asarray(keys)[perm], np.asarray(labels)[perm], layout


def test_sampler():
    from dataloader import ProteinGroupedBatchSampler
    print("[1] ProteinGroupedBatchSampler")
    P, K = 4, 8
    keys, labels, layout = _synthetic_labels()
    s = ProteinGroupedBatchSampler(labels, keys, P, K, seed=42)
    print("  " + s.summary())
    excluded = {"only_pos", "only_neg", "single"}
    check(s.n_proteins_kept == len(layout) - len(excluded),
          f"filter keeps {s.n_proteins_kept} proteins (expected {len(layout) - len(excluded)})")
    check(s.n_pairs_kept == sum(len(v) for k, v in layout.items() if k not in excluded),
          f"filter keeps {s.n_pairs_kept} pairs")

    single_label = dups = wrong_size = excluded_seen = bad_count = oversize = 0
    batch_sizes, selections = set(), {}
    n_passes = 300
    for pass_i in range(n_passes):
        seen = []
        for batch in s:
            batch_sizes.add(len(batch))
            by_prot = {}
            for i in batch:
                by_prot.setdefault(keys[i], []).append(i)
            if len(by_prot) > P:
                oversize += 1
            for prot, idx in by_prot.items():
                seen.append(prot)
                ys = labels[idx]
                if prot in excluded:
                    excluded_seen += 1
                if ys.min() == ys.max():
                    single_label += 1
                if len(set(idx)) != len(idx):
                    dups += 1
                if len(idx) != min(len(layout[prot]), K):
                    wrong_size += 1
                selections.setdefault(prot, set()).add(tuple(sorted(idx)))
        if sorted(seen) != sorted(k for k in layout if k not in excluded):
            bad_count += 1
    check(single_label == 0, f"no single-label protein in {n_passes} passes (found {single_label})")
    check(dups == 0, f"no duplicate pair within a protein's selection (found {dups})")
    check(wrong_size == 0, f"each selection has min(n_pairs, {K}) pairs (violations {wrong_size})")
    check(excluded_seen == 0, "excluded proteins (only_pos / only_neg / single) never sampled")
    check(oversize == 0, f"never more than {P} proteins per batch")
    check(bad_count == 0, "every kept protein appears exactly once per pass")
    check(len(batch_sizes) > 1, f"batch sizes vary: {sorted(batch_sizes)}")
    check(len(selections["one_pos_many_neg"]) > 1 and len(selections["balanced"]) > 1,
          f"selection re-drawn across passes ({len(selections['balanced'])} distinct picks for 'balanced')")
    check(len(selections["tiny"]) == 1 and len(selections["small"]) == 1,
          "proteins with < K pairs always contribute all of their pairs")

    # a second sampler with the same seed reproduces the stream; global RNG is untouched
    torch_state, np_state = torch.get_rng_state(), np.random.get_state()
    a = [b for _ in range(3) for b in ProteinGroupedBatchSampler(labels, keys, P, K, seed=7)]
    b = [b for _ in range(3) for b in ProteinGroupedBatchSampler(labels, keys, P, K, seed=7)]
    check(a == b, "same seed -> identical batch stream")
    check(torch.equal(torch_state, torch.get_rng_state()) and
          all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
              for x, y in zip(np_state, np.random.get_state())),
          "sampler leaves the global torch / numpy RNG state untouched")

    for bad_k in (0, 1):
        try:
            ProteinGroupedBatchSampler(labels, keys, P, bad_k, seed=0)
            check(False, f"DRUGS_PER_PROTEIN={bad_k} rejected")
        except ValueError:
            check(True, f"DRUGS_PER_PROTEIN={bad_k} rejected")


def _synthetic_df(n_proteins=11, seed=3):
    smiles_pool = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "C1CCCCC1", "CC(C)O", "O=C=O", "CCCl",
                   "c1ccncc1", "CC#N", "OCCO", "CCOC(=O)C", "NC(=O)N", "CS(C)=O"]
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_proteins):
        seq = "M" + "ACDEFGHIKL"[p % 10] * (5 + p)
        n = int(rng.integers(1, 14))
        ys = rng.integers(0, 2, size=n)
        if p % 4 == 0:
            ys[:] = 1          # single-label protein: must be filtered out
        for j in range(n):
            rows.append((smiles_pool[int(rng.integers(len(smiles_pool)))], seq, int(ys[j])))
    df = pd.DataFrame(rows, columns=["SMILES", "Protein", "Y"])
    return df.sample(frac=1.0, random_state=1).reset_index(drop=True)


def test_loader_b():
    from configs import get_cfg_defaults
    from dataloader import DTIDataset, build_rank_dataloader
    print("[2] loader B end to end (DTIDataset + rank_collate_func)")
    df = _synthetic_df()
    cfg = get_cfg_defaults()
    cfg.RANK.PROTEINS_PER_BATCH, cfg.RANK.DRUGS_PER_PROTEIN = 3, 4
    loader, sampler = build_rank_dataloader(DTIDataset(df.index.values, df), df, cfg.RANK, seed=0)
    print("  " + sampler.summary())
    sizes, aligned, id_consistent = [], True, True
    seq_of_id = {}
    for _ in range(5):
        for v_d, smiles, proteins, labels, pids in loader:
            sizes.append(len(labels))
            aligned &= v_d.batch_size == len(smiles) == len(proteins) == len(labels) == len(pids)
            for seq, pid in zip(proteins, pids.tolist()):
                id_consistent &= seq_of_id.setdefault(pid, seq) == seq
            for pid in pids.unique():
                ys = labels[pids == pid]
                aligned &= bool(ys.min() != ys.max())
    check(len(set(sizes)) > 1, f"variable batch sizes collated: {sorted(set(sizes))}")
    check(aligned, "graph / smiles / protein / label / protein-id lengths agree; each protein has both labels")
    check(id_consistent and len(seq_of_id) == len(set(seq_of_id.values())),
          "protein id <-> sequence is one-to-one")


def test_loss():
    from models import within_protein_ranking_loss as L
    print("[3] within_protein_ranking_loss")
    y = torch.tensor([1.0, 0.0])
    g = torch.tensor([0, 0])
    eq, n = L(torch.tensor([0.3, 0.3]), y, g, "pairwise")
    check(abs(eq.item() - math.log(2)) < 1e-6 and n == 1, f"pairwise, equal scores: {eq.item():.6f} (log 2 = 0.693147)")
    far, _ = L(torch.tensor([20.0, -20.0]), y, g, "pairwise")
    check(far.item() < 1e-6, f"pairwise, binder far above: {far.item():.3e}")
    wrong = [L(torch.tensor([-d / 2, d / 2]), y, g, "pairwise")[0].item() for d in (0.5, 2.0, 5.0, 20.0)]
    check(all(b > a for a, b in zip(wrong, wrong[1:])) and wrong[0] > math.log(2),
          f"pairwise grows as order gets worse: {[round(w, 4) for w in wrong]}")
    check(abs(wrong[-1] - 20.0) < 1e-6, f"pairwise ~linear (no overflow) when badly wrong: {wrong[-1]:.6f}")

    # matches the naive formula on moderate values; mean over proteins; single-label skipped
    s = torch.tensor([1.0, -0.5, 0.2, 2.0, 0.1, -1.0, 3.0, 0.4])
    y = torch.tensor([1., 0., 0., 1., 0., 1., 1., 1.])
    g = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2])          # protein 2 has positives only
    def naive_pair(sp, sn):
        return np.mean([math.log(1 + math.exp(-(a - b))) for a in sp for b in sn])
    def naive_list(sp, sn, T):
        return -np.mean([math.log(math.exp(a / T) / (math.exp(a / T) + sum(math.exp(b / T) for b in sn))) for a in sp])
    got, n = L(s, y, g, "pairwise")
    want = np.mean([naive_pair([1.0], [-0.5, 0.2]), naive_pair([2.0, -1.0], [0.1])])
    check(n == 2 and abs(got.item() - want) < 1e-6, f"pairwise matches naive formula, single-label protein skipped (n={n})")
    for T in (1.0, 0.5):
        got, n = L(s, y, g, "listwise", temperature=T)
        want = np.mean([naive_list([1.0], [-0.5, 0.2], T), naive_list([2.0, -1.0], [0.1], T)])
        check(n == 2 and abs(got.item() - want) < 1e-6, f"listwise (T={T}) matches naive formula")

    z, n = L(torch.tensor([1.0, 2.0], requires_grad=True), torch.tensor([1., 1.]), torch.tensor([0, 1]), "pairwise")
    check(n == 0 and z.item() == 0.0 and z.requires_grad, "batch with no two-label protein -> 0, n=0, still differentiable")

    s = torch.tensor([1e4, -1e4, 5e3, -3e4, 1e4, 1e4, -1e4, 88.0, -88.0, 1e-8], requires_grad=True)
    y = torch.tensor([1., 0., 1., 0., 0., 1., 1., 1., 0., 0.])
    g = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, 3, 3])
    for kind in ("pairwise", "listwise"):
        for T in (1.0, 0.01):
            s.grad = None
            v, n = L(s, y, g, kind, temperature=T)
            v.backward()
            check(bool(torch.isfinite(v)) and bool(torch.isfinite(s.grad).all()),
                  f"{kind} (T={T}) finite on +-1e4 logits: value {v.item():.4g}, grads finite")


class _TinyModel(nn.Module):
    """Stand-in with CMA's train/eval interface: score from mean node features of each graph."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(75, 1)

    def forward(self, bg_d, smiles, proteins, mode="train"):
        import dgl
        h = dgl.mean_nodes(bg_d, "h")
        score = self.lin(h) + torch.tensor([len(p) * 0.01 for p in proteins]).unsqueeze(1)
        return (None, None, h, score) if mode == "train" else (score, None)


def test_training_step():
    from configs import get_cfg_defaults
    from dataloader import DTIDataset, build_rank_dataloader
    from trainer import Trainer
    from utils import graph_collate_func
    from torch.utils.data import DataLoader
    print("[4] Trainer.train_rank_epoch / flag-off Trainer / test CSV")
    torch.manual_seed(0)
    df = _synthetic_df(n_proteins=9)
    ds = DTIDataset(df.index.values, df)
    cfg = get_cfg_defaults()
    cfg.SOLVER.BATCH_SIZE = 8
    cfg.RANK.USE = True
    cfg.RANK.PROTEINS_PER_BATCH, cfg.RANK.DRUGS_PER_PROTEIN = 2, 4
    with tempfile.TemporaryDirectory() as tmp:
        cfg.RESULT.OUTPUT_DIR = tmp
        loader_a = DataLoader(ds, batch_size=8, shuffle=True, drop_last=True, collate_fn=graph_collate_func)
        loader_b, sampler = build_rank_dataloader(ds, df, cfg.RANK, seed=0)
        test_loader = DataLoader(ds, batch_size=8, shuffle=False, drop_last=False, collate_fn=graph_collate_func)
        model = _TinyModel()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        steps = {"n": 0}
        real_step = opt.step
        def counting_step(*a, **k):
            steps["n"] += 1
            return real_step(*a, **k)
        opt.step = counting_step
        tr = Trainer(model, opt, torch.device("cpu"), loader_a, test_loader, test_loader,
                     rank_dataloader=loader_b, entity_ids=None, **cfg)
        before = model.lin.weight.detach().clone()
        for epoch in range(3):
            tr.current_epoch += 1
            bce_a, bce_b, rank, n_prot = tr.train_rank_epoch()
        check(steps["n"] == 3 * len(loader_a),
              f"one optimiser step per loader-A batch ({steps['n']} steps for 3 x {len(loader_a)} A batches; "
              f"loader B has {len(loader_b)} batches/pass)")
        check(all(math.isfinite(v) for v in tr.rank_log["bce_a"] + tr.rank_log["bce_b"] + tr.rank_log["rank"]),
              "logged BCE-A / BCE-B / rank terms finite")
        check(all(p > 0 for p in tr.rank_log["proteins"]), f"proteins contributing per epoch: {tr.rank_log['proteins']}")
        check(any(p > 1 for p in tr.rank_log["b_passes"]) or len(loader_b) >= len(loader_a),
              f"loader B re-iterated when exhausted (passes per epoch: {tr.rank_log['b_passes']})")
        check(not torch.equal(before, model.lin.weight), "parameters updated")

        # test pass + per-pair CSV
        tr.best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        tr.best_thred = 0.5
        tr.test(dataloader="test")
        out = pd.read_csv(os.path.join(tmp, "test_predictions.csv"))
        # iter7 S-02: structure_coverage appended by _write_test_predictions. This Trainer is
        # built without struct_coverage, so the column is present but all-NaN.
        want_cols = ["row_idx", "drug_id", "smiles", "protein_id", "sequence", "label", "prob",
                     "pred", "bce_loss", "structure_coverage", "protein_input"]
        check(list(out.columns) == want_cols, f"test CSV columns: {list(out.columns)}")
        check(out["structure_coverage"].isna().all(),
              "structure_coverage blank when no coverage map was passed")
        check(len(out) == len(df) and (out.row_idx.values == df.index.values).all()
              and (out.label.values == df.Y.values).all() and (out.smiles.values == df.SMILES.values).all(),
              "test CSV rows aligned with the test dataframe")
        p = out.prob.clip(1e-7, 1 - 1e-7)
        manual = -(out.label * np.log(p) + (1 - out.label) * np.log(1 - p))
        check(np.allclose(manual, out.bce_loss, atol=1e-4) and ((out.prob >= 0.5).astype(int) == out.pred).all(),
              "bce_loss and pred consistent with prob / threshold")

        cfg_off = get_cfg_defaults()
        cfg_off.RESULT.OUTPUT_DIR = tmp
        tr_off = Trainer(_TinyModel(), torch.optim.Adam(model.parameters()), torch.device("cpu"),
                         loader_a, test_loader, test_loader, **cfg_off)
        check(not tr_off.use_rank and tr_off.rank_dataloader is None
              and tr_off.train_table.field_names == ["# Epoch", "Train_loss"],
              "flag-off Trainer: no loader B, baseline train table")


def run_self_test():
    torch.set_num_threads(1)
    for t in (test_sampler, test_loader_b, test_loss, test_training_step):
        try:
            t()
        except Exception as e:   # report and keep going so every section runs
            import traceback
            traceback.print_exc()
            FAILURES.append(f"{t.__name__} raised {type(e).__name__}: {e}")
    print()
    if FAILURES:
        print(f"SELF-TEST FAILED: {len(FAILURES)} check(s)")
        for f in FAILURES:
            print("  - " + f)
        return 1
    print("SELF-TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_self_test())
