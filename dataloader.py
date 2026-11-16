import pandas as pd
import torch.utils.data as data
import torch
import numpy as np
from functools import partial
from dgllife.utils import smiles_to_bigraph, CanonicalAtomFeaturizer, CanonicalBondFeaturizer
from utils import integer_label_protein  # iter1 - DEAD CODE (CO-06): unused, kept intentionally
from utils import graph_collate_func      # ablation-rank-loss: reused by rank_collate_func


class DTIDataset(data.Dataset):         #sets up fuunction for calucalting features and edges
    def __init__(self, list_IDs, df, max_drug_nodes=290):
        self.list_IDs = list_IDs
        self.df = df
        self.max_drug_nodes = max_drug_nodes

        self.atom_featurizer = CanonicalAtomFeaturizer()
        self.bond_featurizer = CanonicalBondFeaturizer(self_loop=True)
        self.fc = partial(smiles_to_bigraph, add_self_loop=True)

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        index = self.list_IDs[index]
        smiles = self.df.iloc[index]['SMILES']

        v_d = self.fc(smiles=smiles, node_featurizer=self.atom_featurizer, edge_featurizer=self.bond_featurizer)
        actual_node_feats = v_d.ndata.pop('h')
        num_actual_nodes = actual_node_feats.shape[0]
        num_virtual_nodes = self.max_drug_nodes - num_actual_nodes
        virtual_node_bit = torch.zeros([num_actual_nodes, 1])
        actual_node_feats = torch.cat((actual_node_feats, virtual_node_bit), 1)
        v_d.ndata['h'] = actual_node_feats
        virtual_node_feat = torch.cat((torch.zeros(num_virtual_nodes, 74), torch.ones(num_virtual_nodes, 1)), 1)
        v_d.add_nodes(num_virtual_nodes, {"h": virtual_node_feat})
        # iter1 - FIXED (SW-07): was v_d.add_self_loop(), which adds a self-loop to *every* node.
        # Real atoms already got one from smiles_to_bigraph(add_self_loop=True) above, so they
        # ended up carrying two, skewing GCN degree normalisation. Only the padding nodes added
        # by add_nodes() lack one, so give a self-loop to exactly those and leave the atoms alone.
        # iter2 - FIXED: DGL 2.5 requires int32 node IDs. torch.arange() defaults to int64,
        # which add_edges() now rejects outright ("Expect argument u to have data type
        # torch.int32") instead of silently casting as older DGL did.
        virtual_node_ids = torch.arange(num_actual_nodes, self.max_drug_nodes, dtype=torch.int32)
        v_d.add_edges(virtual_node_ids, virtual_node_ids)

        # mask-fix: record which nodes are real atoms. Every graph leaves here padded to exactly
        # max_drug_nodes, so models.py could not recover this from batch_num_nodes() - that
        # returns max_drug_nodes for every molecule, making its arange(max) < count comparison
        # unconditionally true and the resulting mask all-ones. Written after add_nodes() so it
        # covers all max_drug_nodes rows, and under a key the GCN's ndata.pop('h') leaves alone.
        v_d.ndata['node_mask'] = torch.cat((
            torch.ones(num_actual_nodes, dtype=torch.bool),
            torch.zeros(num_virtual_nodes, dtype=torch.bool),
        ))

        v_p = self.df.iloc[index]['Protein']
        y = self.df.iloc[index]["Y"]

        return v_d, smiles, v_p, y


# iter1 - FIXED (C-01, C-02): this class was truncated mid-definition. The file ended on
# "return bat" (an undefined name) with no trailing newline, _get_nexts had no return
# statement, and there was no __iter__, __next__ or __len__ at all - so len() in
# Trainer.__init__ raised TypeError before a single batch was ever drawn. Rewritten in full.
class MultiDataLoader(object):  #pairs source and target batches together for CDAN training.
    def __init__(self, dataloaders, n_batches):               #restart the shorter loader
        if n_batches <= 0:
            raise ValueError("n_batches should be > 0")
        self._dataloaders = dataloaders
        self._n_batches = int(np.maximum(1, n_batches))
        self._init_iterators()

    def _init_iterators(self):
        self._iterators = [iter(dl) for dl in self._dataloaders]

    def _get_nexts(self):
        def _get_next_dl_batch(di, dl):
            try:
                batch = next(dl)
            except StopIteration:
                new_dl = iter(self._dataloaders[di])
                self._iterators[di] = new_dl
                batch = next(new_dl)
            return batch          # iter1 - FIXED (C-01): was "return bat"

        return [_get_next_dl_batch(di, dl) for di, dl in enumerate(self._iterators)]

    def __iter__(self):
        # Yields one collated batch per wrapped loader, for self._n_batches steps. The
        # shorter loader is restarted transparently by _get_next_dl_batch above.
        self._init_iterators()
        for _ in range(self._n_batches):
            yield self._get_nexts()

    def __next__(self):
        return self._get_nexts()

    # iter1 - FIXED (C-02): trainer.py calls len(self.train_dataloader) in __init__ and again
    # in train_da_epoch; without this the DA path died at Trainer construction.
    def __len__(self):
        return self._n_batches


# ---------------------------------------------------------------------------------------------
# ablation-rank-loss: protein-grouped loader ("loader B") for the within-protein ranking loss.
# Only built when RANK.USE is True; nothing below is touched by the baseline path.
# ---------------------------------------------------------------------------------------------

class ProteinGroupedBatchSampler(data.Sampler):
    """Yields batches of dataset positions grouped by protein.

    Only proteins with at least one positive AND one negative pair are eligible. One pass
    (one call to __iter__) shuffles the eligible proteins, cuts them into groups of
    proteins_per_batch (the last group may be smaller), and for each protein draws a fresh
    selection of up to drugs_per_protein of its pairs:
      - fewer pairs than drugs_per_protein -> all of them (no padding, no duplicates)
      - otherwise one random positive + one random negative, then the rest drawn at random
        without replacement from the remaining pairs.
    Every pass re-draws both the protein order and the per-protein selection, so batch sizes
    vary. Randomness comes from a private numpy Generator, never the global RNGs.
    """

    def __init__(self, labels, protein_keys, proteins_per_batch, drugs_per_protein, seed):
        if proteins_per_batch < 1:
            raise ValueError(f"RANK.PROTEINS_PER_BATCH must be >= 1, got {proteins_per_batch}")
        if drugs_per_protein < 2:
            raise ValueError(f"RANK.DRUGS_PER_PROTEIN must be >= 2 (one positive + one negative), "
                             f"got {drugs_per_protein}")
        labels = np.asarray(labels).astype(int)
        protein_keys = np.asarray(protein_keys)
        if labels.shape[0] != protein_keys.shape[0]:
            raise ValueError("labels and protein_keys must have the same length")

        self.proteins_per_batch = int(proteins_per_batch)
        self.drugs_per_protein = int(drugs_per_protein)
        self.rng = np.random.default_rng(seed)

        # group positions by protein, in first-appearance order (deterministic)
        groups = {}
        for pos, key in enumerate(protein_keys):
            groups.setdefault(key, []).append(pos)

        self.n_pairs_total = int(labels.shape[0])
        self.n_proteins_total = len(groups)
        self.pos = []   # per kept protein: positions of its positive pairs
        self.neg = []   # per kept protein: positions of its negative pairs
        for positions in groups.values():
            positions = np.asarray(positions, dtype=np.int64)
            y = labels[positions]
            p, n = positions[y == 1], positions[y == 0]
            if len(p) > 0 and len(n) > 0:
                self.pos.append(p)
                self.neg.append(n)
        self.n_proteins_kept = len(self.pos)
        self.n_pairs_kept = int(sum(len(p) + len(n) for p, n in zip(self.pos, self.neg)))
        if self.n_proteins_kept == 0:
            raise ValueError("no training protein has both a positive and a negative pair")

    def summary(self):
        return (f"[RANK] loader B keeps {self.n_proteins_kept}/{self.n_proteins_total} proteins "
                f"({100.0 * self.n_proteins_kept / self.n_proteins_total:.1f}%) and "
                f"{self.n_pairs_kept}/{self.n_pairs_total} pairs "
                f"({100.0 * self.n_pairs_kept / self.n_pairs_total:.1f}%) of the training set; "
                f"{len(self)} batches per pass of <= {self.proteins_per_batch} proteins x "
                f"<= {self.drugs_per_protein} pairs")

    def _select(self, k):
        """Positions for kept protein k: >=1 positive, >=1 negative, no duplicates."""
        p, n = self.pos[k], self.neg[k]
        if len(p) + len(n) <= self.drugs_per_protein:
            return np.concatenate([p, n])
        first_p = self.rng.integers(len(p))
        first_n = self.rng.integers(len(n))
        rest = np.concatenate([np.delete(p, first_p), np.delete(n, first_n)])
        fill = self.rng.choice(rest, size=self.drugs_per_protein - 2, replace=False)
        return np.concatenate([[p[first_p], n[first_n]], fill])

    def __iter__(self):
        order = self.rng.permutation(self.n_proteins_kept)
        for start in range(0, self.n_proteins_kept, self.proteins_per_batch):
            batch = []
            for k in order[start:start + self.proteins_per_batch]:
                batch.extend(int(i) for i in self._select(k))
            yield batch

    def __len__(self):
        return (self.n_proteins_kept + self.proteins_per_batch - 1) // self.proteins_per_batch


class ProteinTaggedDataset(data.Dataset):
    """Wraps a DTIDataset so each item also carries an integer protein id (its sequence's
    index in protein_keys order). Used only by loader B."""

    def __init__(self, base_dataset, protein_keys):
        self.base = base_dataset
        uniq = {}
        self.protein_ids = np.asarray([uniq.setdefault(k, len(uniq)) for k in protein_keys], dtype=np.int64)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        return (*self.base[index], int(self.protein_ids[index]))


def rank_collate_func(list_of_tuples):
    """graph_collate_func plus a LongTensor of protein ids as the fifth element."""
    batch_graph, smiles, proteins, labels = graph_collate_func([t[:4] for t in list_of_tuples])
    protein_ids = torch.tensor([t[4] for t in list_of_tuples], dtype=torch.long)
    return batch_graph, smiles, proteins, labels, protein_ids


def build_rank_dataloader(train_dataset, df_train, rank_cfg, seed, num_workers=0):
    """Loader B: protein-grouped batches over the training set (RANK.USE only)."""
    # the sampler and the protein tags index df_train by position; DTIDataset maps a position
    # through list_IDs, so the two only agree when list_IDs is the identity
    if not np.array_equal(np.asarray(train_dataset.list_IDs), np.arange(len(df_train))):
        raise ValueError("loader B needs train_dataset.list_IDs == range(len(df_train))")
    sampler = ProteinGroupedBatchSampler(labels=df_train["Y"].values,
                                         protein_keys=df_train["Protein"].values,
                                         proteins_per_batch=rank_cfg.PROTEINS_PER_BATCH,
                                         drugs_per_protein=rank_cfg.DRUGS_PER_PROTEIN,
                                         seed=seed)
    tagged = ProteinTaggedDataset(train_dataset, df_train["Protein"].values)
    loader = data.DataLoader(tagged, batch_sampler=sampler, num_workers=num_workers,
                             collate_fn=rank_collate_func)
    return loader, sampler


def build_entity_ids(full_csv_path):
    """drug_id / protein_id maps in first-appearance order of <dataset>/full.csv - the same
    scheme as result/failure_analysis/ids_{drug,protein}.csv, so IDs line up across CSVs."""
    full = pd.read_csv(full_csv_path)
    drug_ids = {s: f"D{i:04d}" for i, s in enumerate(pd.unique(full["SMILES"]), start=1)}
    prot_ids = {s: f"P{i:04d}" for i, s in enumerate(pd.unique(full["Protein"]), start=1)}
    return drug_ids, prot_ids
