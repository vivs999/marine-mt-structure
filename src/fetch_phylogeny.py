#!/usr/bin/env python3
"""
Get a phylogenetic tree for the modelled marine MT cohort from Open Tree of
Life. The tree is for the Blomberg's K and PGLS tests of phylogenetic signal.

The script reads the species list from results/species_level_analysis.csv.
Run src/species_level_analysis.py first.

Usage:
  uv run --with requests python3 src/fetch_phylogeny.py

Output:
  results/phylogeny/cohort_tree.nwk: the induced subtree, in Newick format.
  results/phylogeny/ott_id_mapping.csv: the OTT id and the match quality for
  each species name.
"""

from __future__ import annotations
import csv
from pathlib import Path

import requests

SPECIES_CSV = Path("results/species_level_analysis.csv")
OUT_DIR = Path("results/phylogeny")
OTL_BASE = "https://api.opentreeoflife.org/v3"


def load_species() -> list[str]:
    names = []
    with open(SPECIES_CSV) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            names.append(row["binomial"])
    return names


def match_names(names: list[str]) -> dict:
    """Match all names with one TNRS request. OTL recommends a maximum of about 250 names."""
    r = requests.post(f"{OTL_BASE}/tnrs/match_names",
                       json={"names": names, "do_approximate_matching": True},
                       timeout=60)
    r.raise_for_status()
    return r.json()


def main():
    names = load_species()
    print(f"Loaded {len(names)} species names")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    match_result = match_names(names)
    ott_ids = []
    mapping_rows = []
    unmatched = []

    for res in match_result.get("results", []):
        query_name = res["name"]
        matches = res.get("matches", [])
        if not matches:
            unmatched.append(query_name)
            continue
        best = matches[0]
        taxon = best["taxon"]
        ott_id = taxon["ott_id"]
        ott_ids.append(ott_id)
        mapping_rows.append({
            "query_name": query_name,
            "matched_name": taxon["name"],
            "ott_id": ott_id,
            "is_approximate": best.get("is_approximate_match", False),
            "rank": taxon.get("rank", ""),
        })

    for n in match_result.get("unmatched_names", []):
        if n not in unmatched:
            unmatched.append(n)

    print(f"Matched: {len(ott_ids)}/{len(names)}")
    if unmatched:
        print(f"Unmatched ({len(unmatched)}): {unmatched}")

    with open(OUT_DIR / "ott_id_mapping.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["query_name", "matched_name", "ott_id", "is_approximate", "rank"])
        writer.writeheader()
        writer.writerows(mapping_rows)
    print(f"Saved mapping -> {OUT_DIR}/ott_id_mapping.csv")

    # Get the induced subtree. The OTL induced_subtree call can reject the ids
    # of broken or pruned taxa. If this occurs, remove the ids that the API
    # reports as unavailable, and try again.
    remaining_ids = list(set(ott_ids))
    for attempt in range(5):
        r = requests.post(f"{OTL_BASE}/tree_of_life/induced_subtree",
                           json={"ott_ids": remaining_ids}, timeout=120)
        if r.status_code == 200:
            break
        body = r.json()
        # An OTL error response can give the unavailable ids in "unknown", as a
        # dict of id to reason. It can also give them only in the message.
        # This script reads the ids from "unknown" only.
        msg = body.get("message", "")
        print(f"  attempt {attempt+1}: {r.status_code} {msg[:200]}")
        unknown = body.get("unknown") or {}
        for bad in unknown.keys():
            bad_id = int(bad.lstrip("ott"))
            if bad_id in remaining_ids:
                remaining_ids.remove(bad_id)
        if not unknown:
            # The response gives no unavailable ids. Stop with an error.
            r.raise_for_status()
    else:
        raise SystemExit("Failed to fetch induced subtree after 5 attempts")

    result = r.json()
    newick = result["newick"]
    print(f"Tree covers {len(remaining_ids)} of {len(ott_ids)} matched OTT ids")

    with open(OUT_DIR / "cohort_tree.nwk", "w") as fh:
        fh.write(newick)
    print(f"Saved tree -> {OUT_DIR}/cohort_tree.nwk")


if __name__ == "__main__":
    main()
