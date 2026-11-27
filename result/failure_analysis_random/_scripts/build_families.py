"""Build _families/<dataset>_families.csv from the raw downloads (no network).

One row per protein in the dataset's id map (all proteins of that dataset, every split),
so it joins to every arm's proteins.csv on protein_id. Unresolved proteins are kept with
blank family fields. Nothing is inferred from sequence; no accession is re-pinned.
"""
import csv
import hashlib
import json
import os
from collections import defaultdict

import pandas as pd

ROOT = "/home/dmlab/nisarg/CMA-DTI"
OUT = os.path.join(ROOT, "result/failure_analysis_random/_families")
RAW = os.path.join(OUT, "_raw")

amap = json.load(open(os.path.join(ROOT, "alphafold_data/uniprot_map.json")))["records"]
usable = set(json.load(open(os.path.join(ROOT, "alphafold_data/usable_structures.json")))["records"])
chembl_ver = json.load(open(os.path.join(RAW, "chembl_status.json")))["chembl_db_version"]
uniprot_rel = json.load(open(os.path.join(RAW, "uniprot_release.json")))["X-UniProt-Release"]

# ChEMBL class tree -> (L1, L2) per class id
classes = {c["protein_class_id"]: c for c in json.load(open(os.path.join(RAW, "chembl_protein_classification.json")))}


def l1_l2(cid):
    chain, cur = [], classes[cid]
    while cur is not None:
        chain.append(cur)
        cur = classes.get(cur["parent_id"]) if cur["parent_id"] is not None else None
    by_level = {c["class_level"]: c["pref_name"] for c in chain}
    return by_level.get(1, ""), by_level.get(2, "")


chembl_cls = defaultdict(set)      # accession -> {(L1, L2)}
chembl_seen = set()
for comp in json.load(open(os.path.join(RAW, "chembl_target_components.json"))):
    chembl_seen.add(comp["accession"])
    for pc in comp["protein_classifications"] or []:
        chembl_cls[comp["accession"]].add(l1_l2(pc["protein_classification_id"]))

up = pd.read_csv(os.path.join(RAW, "uniprot_pinned.tsv"), sep="\t", dtype=str, keep_default_na=False).set_index("Entry")
cand_org = pd.read_csv(os.path.join(RAW, "uniprot_candidates_organism.tsv"), sep="\t", dtype=str,
                       keep_default_na=False).set_index("Entry").Organism.to_dict()

ID_MAPS = {"biosnap": os.path.join(ROOT, "result/failure_analysis/ids_protein.csv"),
           "bindingdb": os.path.join(ROOT, "result/failure_analysis_random/_ids/bindingdb_protein_ids.csv")}
TEST_SPLITS = {"biosnap": ["random", "cold_protein", "cold_drug"], "bindingdb": ["random"]}
COLS = ["protein_id", "sequence_md5", "uniprot_acc", "organism", "protein_name", "chembl_target_class_l1",
        "chembl_target_class_l2", "uniprot_family", "source"]


def join(vals):
    vals = sorted({v for v in vals if v})
    return " | ".join(vals)


for ds, idpath in ID_MAPS.items():
    ids = pd.read_csv(idpath)
    rows, structured = [], {}
    for pid, seq in zip(ids.protein_id, ids.sequence):
        md5 = hashlib.md5(seq.encode("utf-8")).hexdigest()
        rec = amap.get(md5)
        assert rec is not None, f"{ds} {pid}: sequence not in alphafold_data/uniprot_map.json"
        structured[pid] = md5 in usable
        acc = rec["accession"] or ""
        row = dict.fromkeys(COLS, "")
        row.update(protein_id=pid, sequence_md5=md5, uniprot_acc=acc)
        if not acc:
            row["source"] = f"unresolved: no UniProt accession (fetch_alphafold status={rec['status']})"
            rows.append(row)
            continue
        cand = [c["accession"] for c in rec["candidates"]]
        orgs = {cand_org.get(a, "?") for a in cand}
        src = [f"accession=alphafold_data/uniprot_map.json pin_rule={rec['pin_rule']} n_exact_seq_candidates={len(cand)}"]
        if len(orgs) > 1:
            src.append(f"candidates_span_{len(orgs)}_organisms(pinned organism not determined by sequence)")
        if acc in up.index:
            u = up.loc[acc]
            row.update(organism=u["Organism"], protein_name=u["Protein names"], uniprot_family=u["Protein families"])
        else:
            src.append(f"accession not returned by UniProt {uniprot_rel}")
        pairs = chembl_cls.get(acc, set())
        row["chembl_target_class_l1"] = join(p[0] for p in pairs)
        row["chembl_target_class_l2"] = join(p[1] for p in pairs)
        if pairs:
            src.append(f"class={chembl_ver} protein_classification via target_component")
        elif acc in chembl_seen:
            src.append(f"class=none ({chembl_ver} target_component has no protein_classification)")
        else:
            src.append(f"class=none (accession not in {chembl_ver} target_component)")
        src.append(f"organism/name/family=UniProt {uniprot_rel}" if acc in up.index else "")
        row["source"] = "; ".join(s for s in src if s)
        rows.append(row)

    df = pd.DataFrame(rows, columns=COLS)
    out = os.path.join(OUT, f"{ds}_families.csv")
    df.to_csv(out, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"WROTE {out}  rows={len(df)}")

    # coverage over the test proteins of each split used by the arms
    for split in TEST_SPLITS[ds]:
        test = set(pd.read_csv(os.path.join(ROOT, f"datasets/{ds}/{split}/test.csv")).Protein)
        sub = df[ids.sequence.isin(test).values]
        has_acc = sub.uniprot_acc != ""
        has_l2 = sub.chembl_target_class_l2 != ""
        has_l1 = sub.chembl_target_class_l1 != ""
        st = sub.protein_id.map(structured)
        print(f"COVERAGE {ds} {split} test proteins={len(sub)}  accession={has_acc.sum()}  "
              f"chembl_L1={has_l1.sum()}  chembl_L2={has_l2.sum()}  "
              f"uniprot_family_only(no L1)={(has_acc & ~has_l1 & (sub.uniprot_family != '')).sum()}")
        print(f"   unresolved (no accession) = {(~has_acc).sum()}: with AlphaFold structure "
              f"{(~has_acc & st).sum()}, without {(~has_acc & ~st).sum()}")
        print(f"   no L2 class (incl. no accession) = {(~has_l2).sum()}: with AlphaFold structure "
              f"{(~has_l2 & st).sum()}, without {(~has_l2 & ~st).sum()}")
        multi = sub.source.str.contains("candidates_span").sum()
        print(f"   accession pinned among exact-sequence candidates from >1 organism = {multi}")
