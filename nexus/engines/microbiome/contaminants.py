"""Genera that labs have found in blank controls.

Table 1 of Salter SJ, et al. BMC Biol. 2014;12:87, doi:10.1186/s12915-014-0087-z (CC BY 4.0). Being
listed doesn't make a genus a contaminant: Streptococcus lives in people too.
"""

import re

SOURCE = "Salter et al. 2014, doi:10.1186/s12915-014-0087-z"

REPORTED = frozenset(
    [
        "Afipia",
        "Aquabacterium",
        "Asticcacaulis",
        "Aurantimonas",
        "Beijerinckia",
        "Bosea",
        "Bradyrhizobium",
        "Brevundimonas",
        "Caulobacter",
        "Craurococcus",
        "Devosia",
        "Hoeflea",
        "Mesorhizobium",
        "Methylobacterium",
        "Novosphingobium",
        "Ochrobactrum",
        "Paracoccus",
        "Pedomicrobium",
        "Phyllobacterium",
        "Rhizobium",
        "Roseomonas",
        "Sphingobium",
        "Sphingomonas",
        "Sphingopyxis",
        "Acidovorax",
        "Azoarcus",
        "Azospira",
        "Burkholderia",
        "Comamonas",
        "Cupriavidus",
        "Curvibacter",
        "Delftia",
        "Duganella",
        "Herbaspirillum",
        "Janthinobacterium",
        "Kingella",
        "Leptothrix",
        "Limnobacter",
        "Massilia",
        "Methylophilus",
        "Methyloversatilis",
        "Oxalobacter",
        "Pelomonas",
        "Polaromonas",
        "Ralstonia",
        "Schlegelella",
        "Sulfuritalea",
        "Undibacterium",
        "Variovorax",
        "Acinetobacter",
        "Enhydrobacter",
        "Enterobacter",
        "Escherichia",
        "Nevskia",
        "Pseudomonas",
        "Pseudoxanthomonas",
        "Psychrobacter",
        "Stenotrophomonas",
        "Xanthomonas",
        "Aeromicrobium",
        "Arthrobacter",
        "Beutenbergia",
        "Brevibacterium",
        "Corynebacterium",
        "Curtobacterium",
        "Dietzia",
        "Geodermatophilus",
        "Janibacter",
        "Kocuria",
        "Microbacterium",
        "Micrococcus",
        "Microlunatus",
        "Patulibacter",
        "Propionibacterium",
        "Rhodococcus",
        "Tsukamurella",
        "Abiotrophia",
        "Bacillus",
        "Brevibacillus",
        "Brochothrix",
        "Facklamia",
        "Paenibacillus",
        "Streptococcus",
        "Chryseobacterium",
        "Dyadobacter",
        "Flavobacterium",
        "Hydrotalea",
        "Niastella",
        "Olivibacter",
        "Pedobacter",
        "Wautersiella",
        "Deinococcus",
    ]
)
# Genera split since from one on the list, which a current reference calls by the newer name.
SPLIT_FROM = {"Cutibacterium": "Propionibacterium", "Paraburkholderia": "Burkholderia"}

_WORD = re.compile(r"[A-Za-z]+")


def is_reported_contaminant(taxon: str) -> bool:
    """Only a genus can match, never a family or an unplaced read."""
    if taxon.startswith("unclassified"):
        return False
    # "Escherichia-Shigella" and "Bacillus (Bacillaceae)" are named for their first word.
    word = _WORD.match(taxon)
    return word is not None and SPLIT_FROM.get(word.group(), word.group()) in REPORTED
