#!/usr/bin/env python3
"""Protein-sequence-cluster split for BindingDB (homology-aware cold-protein split).

No test protein should have a close homologue in training. Grouping is the union
of two relations, merged with union-find:

  (a) MMseqs2 clusters   (default: >= 40% identity, >= 80% bidirectional coverage)
  (b) proteins whose first --max-residues residues are identical

(b) exists because the model only ever sees a truncated prefix: the ESM-2 /
SaProt tokenizers are called with max_length=512, which keeps 510 residues
(models.py:188, encoders/saprot.py:42). Two proteins that differ only past
residue 510 are the SAME input to the model, so they must not be split across
partitions even when MMseqs2 cannot cluster them - at -c 0.8 --cov-mode 0 it
often cannot, because the shorter sequence covers under 80% of the longer one.

WHOLE merged groups are assigned to train/val/test, so a group never spans two
partitions. The 70/10/20 target applies to PAIRS, not groups.

This is NOT the DrugBAN cross-domain split in datasets/bindingdb/cluster/;
the drug_cluster / target_cluster columns of full.csv are ignored.

Run from the repo root:
    python scripts/make_cluster_split.py [--mmseqs /path/to/mmseqs]

Reads (never modifies):
    datasets/bindingdb/full.csv
Writes (only):
    datasets/bindingdb/protein_cluster/{train,val,test}.csv   (SMILES,Protein,Y)
    datasets/bindingdb/protein_cluster/split_assignments.csv
    datasets/bindingdb/protein_cluster/split_report.txt
MMseqs2 inputs/outputs/tmp live in a work dir inside the output dir and are
removed on exit (success or failure).

protein_index is 1-based first-appearance order of Protein in full.csv, i.e.
protein_index i == protein_id "P{i:04d}" from dataloader.build_entity_ids.
cluster_id is the merged group: the smallest protein_index in the component.
mmseqs_cluster_id keeps the pre-merge MMseqs2 representative for provenance.

The leak check stays as a post-condition. The union-find above should make it
pass by construction; it is re-verified on the realised partitions anyway and
exits 1 if it ever fails, so a bug in the merge cannot slip through silently.

Exit codes: 0 ok; 1 leak check failed; 2 setup/input/mmseqs error.
"""
import argparse
import hashlib
import os
import random
import shlex
import shutil
import subprocess
import sys

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_INPUT = os.path.join("datasets", "bindingdb", "full.csv")
DEFAULT_OUT = os.path.join("datasets", "bindingdb", "protein_cluster")
SCHEMA_REF = os.path.join("datasets", "bindingdb", "random", "train.csv")

DRUG, PROT, LABEL = "SMILES", "Protein", "Y"
COLUMNS = [DRUG, PROT, LABEL]
PARTS = ("train", "val", "test")
FRACS = {"train": 0.7, "val": 0.1, "test": 0.2}
MIN_POS = MIN_NEG = 5  # eligibility for the primary (per-protein) metric


def die(msg, code=2):
    print("ERROR: " + msg, file=sys.stderr)
    sys.exit(code)


def repo_path(p):
    return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--min-seq-id", type=float, default=0.4)
    ap.add_argument("--coverage", "-c", type=float, default=0.8)
    ap.add_argument("--cov-mode", type=int, default=0,
                    help="mmseqs --cov-mode (0 = coverage of query AND target)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-residues", type=int, default=510,
                    help="residues the model actually sees; proteins sharing this prefix are "
                         "merged into one group and the leak check is run on it. 510 = the "
                         "tokenizers' max_length=512 minus the <cls>/<eos> tokens (default: 510)")
    ap.add_argument("--mmseqs", default="mmseqs", help="mmseqs binary name or path")
    ap.add_argument("--threads", type=int, default=None,
                    help="passed as --threads to mmseqs if set (mmseqs default: all cores)")
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- 1
def load_pairs(path, log):
    df = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        die("{} lacks columns {}".format(path, missing))
    df = df[COLUMNS].copy()  # drug_cluster / target_cluster deliberately ignored
    n_raw = len(df)
    key = [DRUG, PROT]

    conflicting = df.groupby(key)[LABEL].nunique()
    conflicting = conflicting[conflicting > 1]
    if len(conflicting):
        die("{} (SMILES, Protein) pairs carry contradictory labels; refusing to pick one. "
            "First few:\n{}".format(len(conflicting), conflicting.head().to_string()))

    dup = df.duplicated(key, keep="first")
    n_dup = int(dup.sum())
    if n_dup:
        df = df[~dup].reset_index(drop=True)
    assert not df.duplicated(key).any(), "pairs not unique on (SMILES, Protein)"
    log("[load] {}".format(path))
    log("  rows read                     : {}".format(n_raw))
    log("  duplicate (SMILES,Protein) rows removed (same label): {}".format(n_dup))
    log("  pairs {} | proteins {} | drugs {} | positive rate {:.4f}".format(
        len(df), df[PROT].nunique(), df[DRUG].nunique(), df[LABEL].mean()))
    return df


# --------------------------------------------------------------------------- 2
def protein_table(df):
    seqs = pd.unique(df[PROT])
    prot = pd.DataFrame({"protein_index": range(1, len(seqs) + 1), PROT: seqs})
    prot["sequence_length"] = prot[PROT].str.len()
    return prot


def write_fasta(prot, path):
    with open(path, "w") as fh:
        for idx, seq in zip(prot["protein_index"], prot[PROT]):
            fh.write(">{}\n{}\n".format(idx, seq))


# --------------------------------------------------------------------------- 3
def mmseqs_cmd(args, fasta, prefix, tmpdir):
    cmd = [args.mmseqs, "easy-cluster", fasta, prefix, tmpdir,
           "--min-seq-id", str(args.min_seq_id), "-c", str(args.coverage),
           "--cov-mode", str(args.cov_mode)]
    if args.threads is not None:
        cmd += ["--threads", str(args.threads)]
    return cmd


def resolve_mmseqs(binary):
    exe = shutil.which(binary)
    if exe is None:
        die("mmseqs binary '{}' not found (not on PATH / not executable).\n"
            "  Install MMseqs2, e.g.  conda install -c conda-forge -c bioconda mmseqs2\n"
            "  or download a static build from https://github.com/soedinglab/MMseqs2/releases\n"
            "  and pass  --mmseqs /path/to/mmseqs".format(binary))
    return exe


def mmseqs_version(exe):
    try:
        return subprocess.run([exe, "version"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def run_mmseqs(cmd, logfile):
    with open(logfile, "w") as fh:
        res = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        with open(logfile) as fh:
            tail = fh.read()[-3000:]
        die("mmseqs exited with code {}. Command:\n  {}\nLast output:\n{}".format(
            res.returncode, " ".join(shlex.quote(c) for c in cmd), tail))


# --------------------------------------------------------------------------- 4
def parse_clusters(tsv, prot):
    cl = pd.read_csv(tsv, sep="\t", header=None, names=["rep", "member"], dtype=int)
    expected = set(prot["protein_index"])
    if cl["member"].duplicated().any():
        die("cluster TSV lists a protein in more than one cluster")
    if set(cl["member"]) != expected:
        die("cluster TSV covers {} proteins, expected {}".format(cl["member"].nunique(), len(expected)))
    return dict(zip(cl["member"], cl["rep"]))


# ------------------------------------------------------------------------- 4b
def truncated_groups(prot, max_residues):
    """protein_index lists for each set of proteins sharing their first
    max_residues residues. Only groups of 2+ are returned."""
    key = prot[PROT].str.slice(0, max_residues)
    by_prefix = prot.groupby(key.values)["protein_index"].apply(list)
    return [sorted(v) for v in by_prefix if len(v) > 1]


def merge_groups(prot, member2rep, trunc_groups):
    """Union-find over protein_index: merge MMseqs2 clusters with the
    identical-prefix groups. Returns (protein_index -> group_id, n_merges),
    where group_id is the smallest protein_index in the component."""
    parent = {i: i for i in prot["protein_index"]}

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:            # path compression
            parent[x], x = root, parent[x]
        return root

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        lo, hi = (ra, rb) if ra < rb else (rb, ra)
        parent[hi] = lo                     # smallest index wins: deterministic
        return True

    for member, rep in member2rep.items():
        union(member, rep)
    n_before = len({find(i) for i in parent})

    merges = 0
    for group in trunc_groups:
        head = group[0]
        for other in group[1:]:
            merges += union(head, other)

    group_of = {i: find(i) for i in parent}
    n_after = len(set(group_of.values()))
    assert n_before - n_after == merges, "union-find bookkeeping disagrees"
    return group_of, merges, n_before


# --------------------------------------------------------------------------- 5
def assign_clusters(cluster_pairs, seed, n_total):
    """Shuffle clusters (fixed seed), then greedy: each cluster goes to the partition
    whose pair count is furthest below its 70/10/20 target. Whole clusters only."""
    order = sorted(cluster_pairs)
    random.Random(seed).shuffle(order)
    target = {p: FRACS[p] * n_total for p in PARTS}
    filled = {p: 0 for p in PARTS}
    out = {}
    for cid in order:
        part = max(PARTS, key=lambda p: (target[p] - filled[p], -PARTS.index(p)))
        out[cid] = part
        filled[part] += cluster_pairs[cid]
    return out


# --------------------------------------------------------------------------- 8
def leak_check(prot, max_residues):
    h = prot[PROT].str.slice(0, max_residues).map(
        lambda s: hashlib.sha1(s.encode()).hexdigest())
    tmp = prot.assign(trunc_hash=h)
    nparts = tmp.groupby("trunc_hash")["partition"].nunique()
    bad = nparts[nparts > 1].index
    return tmp[tmp["trunc_hash"].isin(bad)].sort_values(["trunc_hash", "protein_index"])


# --------------------------------------------------------------------------- 9
def dist_line(s):
    q = s.quantile([0, .25, .5, .75, .9, 1]).tolist()
    return "n={} mean={:.1f} | min={:.0f} p25={:.0f} median={:.0f} p75={:.0f} p90={:.0f} max={:.0f}".format(
        len(s), s.mean(), *q)


def binned(s, edges, unit):
    cats = pd.cut(s, bins=edges, right=True)
    counts = cats.value_counts(sort=False)
    rows = []
    for iv, n in counts.items():
        a, b = int(iv.left) + 1, iv.right
        lab = "{}".format(a) if b == a else ("{}-{}".format(a, int(b)) if b != float("inf") else ">={}".format(a))
        rows.append("    {:>10s} {:<8s}: {:>5d}".format(lab, unit, int(n)))
    return rows


def build_report(df, prot, args, cmd, version, leaks, merge_info):
    L = []
    n = len(df)
    L.append("=" * 78)
    L.append("BindingDB protein-sequence-cluster split")
    L.append("=" * 78)
    L.append("input       : {}".format(args.input))
    L.append("output dir  : {}".format(args.out_dir))
    L.append("seed        : {}".format(args.seed))
    L.append("max residues: {} (the span the model sees; drives grouping and the leak check)".format(
        args.max_residues))
    L.append("target      : 70/10/20 of PAIRS; whole groups only; greedy fill on shuffled groups")
    L.append("")
    L.append("[clustering]")
    L.append("  mmseqs version : {}".format(version))
    L.append("  command        : {}".format(" ".join(shlex.quote(c) for c in cmd)))
    L.append("  thresholds     : --min-seq-id {}  -c {}  --cov-mode {}".format(
        args.min_seq_id, args.coverage, args.cov_mode))
    L.append("  (FASTA headers are protein_index; mmseqs paths above were temporary and deleted)")
    L.append("")

    L.append("[grouping: mmseqs clusters UNION identical first-{} residues]".format(args.max_residues))
    L.append("  mmseqs clusters                    : {}".format(merge_info["mmseqs_clusters"]))
    L.append("  identical-prefix groups (>=2 prot) : {} covering {} proteins".format(
        merge_info["trunc_groups"], merge_info["trunc_proteins"]))
    L.append("  of those, NOT already in one mmseqs cluster : {}".format(
        merge_info["trunc_groups_split_by_mmseqs"]))
    L.append("  union-find merges performed        : {}".format(merge_info["merges"]))
    L.append("  final groups assigned to partitions: {}".format(merge_info["groups"]))
    L.append("  (a group is the unit of assignment; cluster_id = smallest protein_index in it)")
    L.append("")

    L.append("[partitions]")
    L.append("  {:<6s} {:>7s} {:>7s} {:>9s} {:>7s} {:>9s} {:>9s} {:>8s}".format(
        "part", "pairs", "%pairs", "proteins", "%prot", "clusters", "drugs", "pos_rate"))
    for p in PARTS + ("all",):
        d = df if p == "all" else df[df.partition == p]
        pr = prot if p == "all" else prot[prot.partition == p]
        L.append("  {:<6s} {:>7d} {:>6.2f}% {:>9d} {:>6.2f}% {:>9d} {:>9d} {:>8.4f}".format(
            p, len(d), 100 * len(d) / n, len(pr), 100 * len(pr) / len(prot),
            pr.cluster_id.nunique(), d[DRUG].nunique(), d[LABEL].mean()))
    drug_sets = {p: set(df.loc[df.partition == p, DRUG]) for p in PARTS}
    te_drugs = drug_sets["test"]
    L.append("  (drugs are NOT held out: {} of {} test drugs also appear in train)".format(
        len(te_drugs & drug_sets["train"]), len(te_drugs)))
    L.append("")

    te = prot[prot.partition == "test"]
    elig = te[(te.n_pos >= MIN_POS) & (te.n_neg >= MIN_NEG)]
    L.append("[eligibility: test proteins with >= {} positives AND >= {} negatives]".format(MIN_POS, MIN_NEG))
    L.append("  eligible test proteins : {} of {} ({:.1f}%)".format(len(elig), len(te), 100 * len(elig) / max(len(te), 1)))
    L.append("  pairs on eligible      : {} of {} test pairs ({:.1f}%)".format(
        int(elig.n_pairs.sum()), int(te.n_pairs.sum()), 100 * elig.n_pairs.sum() / max(te.n_pairs.sum(), 1)))
    L.append("  clusters represented   : {} of {} test clusters".format(elig.cluster_id.nunique(), te.cluster_id.nunique()))
    for p in ("train", "val"):
        q = prot[prot.partition == p]
        e = q[(q.n_pos >= MIN_POS) & (q.n_neg >= MIN_NEG)]
        L.append("  (for reference, {:<5s}: {} of {} proteins eligible)".format(p, len(e), len(q)))
    L.append("")

    L.append("[pairs per test protein]")
    L.append("  " + dist_line(te.n_pairs))
    L.extend(binned(te.n_pairs, [0, 1, 4, 9, 19, 49, 99, 499, float("inf")], "pairs"))
    L.append("  positives per test protein: " + dist_line(te.n_pos))
    L.append("  negatives per test protein: " + dist_line(te.n_neg))
    L.append("  test proteins with only one class: {} all-pos, {} all-neg".format(
        int((te.n_neg == 0).sum()), int((te.n_pos == 0).sum())))
    L.append("")

    cs = prot.groupby("cluster_id").agg(size=("protein_index", "size"), pairs=("n_pairs", "sum"),
                                        partition=("partition", "first"))
    L.append("[group size distribution, post-merge]  ({} groups over {} proteins)".format(
        len(cs), len(prot)))
    L.append("  proteins/group: " + dist_line(cs["size"]))
    L.extend(binned(cs["size"], [0, 1, 2, 4, 9, 19, 49, float("inf")], "proteins"))
    L.append("  singleton groups: {} ({:.1f}% of proteins)".format(
        int((cs["size"] == 1).sum()), 100 * (cs["size"] == 1).sum() / len(prot)))
    L.append("  pairs/group   : " + dist_line(cs["pairs"]))
    L.append("  largest groups by pairs:")
    L.append("    {:>10s} {:>8s} {:>7s} {:>7s}  {}".format("cluster_id", "proteins", "pairs", "%pairs", "partition"))
    for cid, r in cs.sort_values("pairs", ascending=False).head(10).iterrows():
        L.append("    {:>10d} {:>8d} {:>7d} {:>6.2f}%  {}".format(cid, r["size"], r["pairs"], 100 * r["pairs"] / n, r["partition"]))
    L.append("")

    over = prot[prot.sequence_length > args.max_residues]
    L.append("[sequences longer than --max-residues {}]".format(args.max_residues))
    L.append("  proteins: {} of {} ({:.1f}%) | pairs on them: {}".format(
        len(over), len(prot), 100 * len(over) / len(prot), int(over.n_pairs.sum())))
    L.append("  by partition: " + ", ".join("{} {}".format(p, int((over.partition == p).sum())) for p in PARTS))
    L.append("")

    L.append("[leak check (post-condition): sha1 of first {} residues -> one partition]".format(
        args.max_residues))
    groups = prot.assign(h=prot[PROT].str.slice(0, args.max_residues)).groupby("h").size()
    L.append("  hash groups: {} for {} proteins ({} groups with >1 protein)".format(
        len(groups), len(prot), int((groups > 1).sum())))
    if len(leaks) == 0:
        L.append("  PASSED: no truncated-sequence group spans more than one partition")
    else:
        L.append("  FAILED: {} groups ({} proteins) span multiple partitions".format(
            leaks.trunc_hash.nunique(), len(leaks)))
        L.append("  train/val/test.csv were NOT written.")
        for hsh, g in leaks.groupby("trunc_hash", sort=False):
            L.append("   group {}".format(hsh[:12]))
            for _, r in g.iterrows():
                L.append("     protein_index={:<5d} cluster_id={:<5d} partition={:<5s} len={}".format(
                    r.protein_index, r.cluster_id, r.partition, r.sequence_length))
    L.append("")
    return "\n".join(L)


def main(argv=None):
    args = parse_args(argv)
    args.input, args.out_dir = repo_path(args.input), repo_path(args.out_dir)
    exe = resolve_mmseqs(args.mmseqs)  # fail fast, before any writes

    if not os.path.isfile(args.input):
        die("input not found: " + args.input)
    ref_cols = pd.read_csv(repo_path(SCHEMA_REF), nrows=0).columns.tolist()
    if ref_cols != COLUMNS:
        die("random/ split schema is {}, expected {}".format(ref_cols, COLUMNS))

    df = load_pairs(args.input, print)
    prot = protein_table(df)

    os.makedirs(args.out_dir, exist_ok=True)
    work = os.path.join(args.out_dir, "_mmseqs_work")
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    try:
        fasta = os.path.join(work, "proteins.fasta")
        prefix = os.path.join(work, "clu")
        tmpdir = os.path.join(work, "tmp")
        write_fasta(prot, fasta)
        cmd = mmseqs_cmd(args, fasta, prefix, tmpdir)
        version = mmseqs_version(exe)
        print("\n[mmseqs] {}\n  {}".format(version, " ".join(shlex.quote(c) for c in cmd)))
        run_mmseqs([exe] + cmd[1:], os.path.join(work, "mmseqs.log"))
        member2rep = parse_clusters(prefix + "_cluster.tsv", prot)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        print("  removed mmseqs work dir {}".format(work))

    # merge MMseqs2 clusters with the identical-prefix groups, then assign
    prot["mmseqs_cluster_id"] = prot["protein_index"].map(member2rep)
    tg = truncated_groups(prot, args.max_residues)
    group_of, n_merges, n_mmseqs_clusters = merge_groups(prot, member2rep, tg)
    prot["cluster_id"] = prot["protein_index"].map(group_of)
    merge_info = {
        "mmseqs_clusters": n_mmseqs_clusters,
        "trunc_groups": len(tg),
        "trunc_proteins": sum(len(g) for g in tg),
        "merges": n_merges,
        "groups": prot["cluster_id"].nunique(),
        "trunc_groups_split_by_mmseqs": sum(
            1 for g in tg if prot.set_index("protein_index").loc[g, "mmseqs_cluster_id"].nunique() > 1),
    }
    print("\n[merge] {} mmseqs clusters + {} identical-prefix groups ({} proteins) "
          "-> {} merges -> {} final groups".format(
              merge_info["mmseqs_clusters"], merge_info["trunc_groups"],
              merge_info["trunc_proteins"], merge_info["merges"], merge_info["groups"]))

    stats = df.groupby(PROT)[LABEL].agg(n_pairs="size", n_pos="sum")
    prot = prot.join(stats, on=PROT)
    prot["n_neg"] = prot["n_pairs"] - prot["n_pos"]
    cluster_pairs = prot.groupby("cluster_id")["n_pairs"].sum().to_dict()
    part_of = assign_clusters(cluster_pairs, args.seed, len(df))
    prot["partition"] = prot["cluster_id"].map(part_of)

    assert prot.groupby("cluster_id")["partition"].nunique().max() == 1
    assert prot.groupby("mmseqs_cluster_id")["partition"].nunique().max() == 1, \
        "an mmseqs cluster spans partitions: the merge lost a cluster edge"
    df["partition"] = df[PROT].map(dict(zip(prot[PROT], prot["partition"])))
    assert df["partition"].notna().all()

    leaks = leak_check(prot, args.max_residues)
    report = build_report(df, prot, args, cmd, version, leaks, merge_info)

    prot[["protein_index", "cluster_id", "mmseqs_cluster_id", "partition",
          "sequence_length", "n_pairs", "n_pos", "n_neg"]] \
        .to_csv(os.path.join(args.out_dir, "split_assignments.csv"), index=False)
    with open(os.path.join(args.out_dir, "split_report.txt"), "w") as fh:
        fh.write(report + "\n")
    print("\n" + report)

    if len(leaks):
        die("leak check failed: {} truncated-sequence groups span partitions (see above)".format(
            leaks.trunc_hash.nunique()), code=1)

    for p in PARTS:
        path = os.path.join(args.out_dir, p + ".csv")
        df.loc[df.partition == p, COLUMNS].to_csv(path, index=False)
        print("wrote {} ({} rows)".format(path, int((df.partition == p).sum())))
    print("wrote {}".format(os.path.join(args.out_dir, "split_assignments.csv")))
    print("wrote {}".format(os.path.join(args.out_dir, "split_report.txt")))


if __name__ == "__main__":
    main()
