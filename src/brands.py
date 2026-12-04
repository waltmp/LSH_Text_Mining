"""Manually compiled list of TV brands, used for MSM's 'different brand' rule.

The list maps spelling variants to one canonical brand. The brand of a product
is taken from its 'Brand'/'Brand Name' attribute if present, otherwise from the
title. If no brand can be found the rule is not applied (unknown != different).
"""
import re

BRAND_VARIANTS = {
    "affinity": "affinity", "avue": "avue", "azend": "azend", "coby": "coby",
    "compaq": "compaq", "contex": "contex", "craig": "craig",
    "curtisyoung": "curtisyoung", "curtis young": "curtisyoung",
    "dynex": "dynex", "elo": "elo", "element": "element", "epson": "epson",
    "gpx": "gpx", "haier": "haier", "hannspree": "hannspree",
    "hello kitty": "hello kitty", "hisense": "hisense", "hp": "hp",
    "insignia": "insignia", "jvc": "jvc", "lg": "lg", "magnavox": "magnavox",
    "mitsubishi": "mitsubishi", "naxa": "naxa", "nec": "nec", "optoma": "optoma",
    "panasonic": "panasonic", "pansonic": "panasonic", "philips": "philips",
    "proscan": "proscan", "pyle": "pyle", "rca": "rca", "samsung": "samsung",
    "sansui": "sansui", "sanyo": "sanyo", "sceptre": "sceptre", "seiki": "seiki",
    "sharp": "sharp", "sigmac": "sigmac", "sony": "sony",
    "sunbrite": "sunbrite", "sunbritetv": "sunbrite", "supersonic": "supersonic",
    "tcl": "tcl", "toshiba": "toshiba", "upstar": "upstar", "venturer": "venturer",
    "viewsonic": "viewsonic", "viore": "viore", "vizio": "vizio",
    "westinghouse": "westinghouse",
}
# longest variants first so that e.g. 'hello kitty' wins over shorter matches
_PATTERN = re.compile(r"\b(" + "|".join(sorted(map(re.escape, BRAND_VARIANTS),
                                                    key=len, reverse=True)) + r")\b")


def find_brand(text: str) -> str | None:
    m = _PATTERN.search(text.lower())
    return BRAND_VARIANTS[m.group(1)] if m else None


def get_brand(product) -> str | None:
    for k, v in product.features.items():
        if k.lower().startswith("brand"):
            b = find_brand(v)
            if b:
                return b
    return find_brand(product.title)
