"""Download raw annotation for the accessions pinned by scripts/fetch_alphafold.py.

Read-only w.r.t. the project: reads alphafold_data/uniprot_map.json, writes only under
result/failure_analysis_random/_families/_raw/. Network: ChEMBL REST + UniProt REST.

  chembl_status.json                 ChEMBL release info
  chembl_protein_classification.json full ChEMBL protein classification tree
  chembl_target_components.json      target_component rows for pinned accessions
  uniprot_pinned.tsv                 accession, organism, protein name, families, keywords
  uniprot_candidates_organism.tsv    organism of every exact-sequence candidate accession
  uniprot_release.json               X-UniProt-Release headers
"""
import json
import os
import time
import urllib.parse
import urllib.request

ROOT = "/home/dmlab/nisarg/CMA-DTI"
RAW = os.path.join(ROOT, "result/failure_analysis_random/_families/_raw")
os.makedirs(RAW, exist_ok=True)
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"
UNIPROT = "https://rest.uniprot.org/uniprotkb/accessions"


def get(url, tries=5):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "cma-dti-families/1.0"}),
                                        timeout=120) as r:
                return r.read().decode("utf-8"), dict(r.headers)
        except Exception as e:
            if t == tries - 1:
                raise
            print(f"retry {t + 1} {url[:120]}: {e}")
            time.sleep(5 * (t + 1))


records = json.load(open(os.path.join(ROOT, "alphafold_data/uniprot_map.json")))["records"]
pinned = sorted({r["accession"] for r in records.values() if r["accession"]})
candidates = sorted({c["accession"] for r in records.values() for c in r["candidates"]})
print(f"{len(pinned)} pinned accessions, {len(candidates)} candidate accessions")

# ChEMBL
body, _ = get(f"{CHEMBL}/status.json")
open(os.path.join(RAW, "chembl_status.json"), "w").write(body)

classes = []
url = f"{CHEMBL}/protein_classification.json?limit=1000"
while url:
    page = json.loads(get(url)[0])
    classes += page["protein_classifications"]
    url = ("https://www.ebi.ac.uk" + page["page_meta"]["next"]) if page["page_meta"]["next"] else None
json.dump(classes, open(os.path.join(RAW, "chembl_protein_classification.json"), "w"))
print(f"chembl classes: {len(classes)}")

components = []
for i in range(0, len(pinned), 50):
    batch = pinned[i:i + 50]
    url = f"{CHEMBL}/target_component.json?limit=1000&accession__in={','.join(batch)}"
    while url:
        page = json.loads(get(url)[0])
        for c in page["target_components"]:
            components.append({k: c.get(k) for k in ("accession", "component_id", "component_type", "description",
                                                       "organism", "protein_classifications")})
        url = ("https://www.ebi.ac.uk" + page["page_meta"]["next"]) if page["page_meta"]["next"] else None
    time.sleep(0.2)
json.dump(components, open(os.path.join(RAW, "chembl_target_components.json"), "w"))
print(f"chembl target components: {len(components)} rows for {len({c['accession'] for c in components})} accessions")


# UniProt
def uniprot_tsv(accs, fields, out):
    header, rows, release = None, [], None
    for i in range(0, len(accs), 200):
        q = urllib.parse.urlencode({"accessions": ",".join(accs[i:i + 200]), "fields": fields, "format": "tsv"})
        body, hdr = get(f"{UNIPROT}?{q}")
        release = {k: v for k, v in hdr.items() if k.lower().startswith("x-uniprot-release")}
        lines = body.rstrip("\n").split("\n")
        header = lines[0]
        rows += lines[1:]
        time.sleep(0.2)
    open(os.path.join(RAW, out), "w").write("\n".join([header] + rows) + "\n")
    print(f"{out}: {len(rows)} rows")
    return release


rel = uniprot_tsv(pinned, "accession,organism_name,organism_id,protein_name,protein_families,keyword", "uniprot_pinned.tsv")
uniprot_tsv(candidates, "accession,organism_name", "uniprot_candidates_organism.tsv")
json.dump(rel, open(os.path.join(RAW, "uniprot_release.json"), "w"))
print("uniprot release:", rel)
