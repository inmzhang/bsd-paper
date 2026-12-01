"""Verify the five representative reductions reported in the results text."""

import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
FACTOR = r"\$\{\\sim\}(\d+(?:\.\d+)?)\\times\$"
ROWS = [
    ("MWPM", "surface_d11", 0.001, "mwpm", "bsd_mwpm",
     "subsec:surface", FACTOR + r"\s+at\s+\$d\s*=\s*11\$"),
    ("Chromobius", "color_d13", 0.001, "chromobius", "bsd_chromobius",
     "subsec:color", r"\breaching\s+" + FACTOR + r"\s+at\s+\$d\s*=\s*13\$"),
    ("Tesseract", "color_d13", 0.001, "split_tesseract", "bsd_tesseract",
     "subsec:color", r"\\textsc\{Split-Tesseract\}\s+by\s+" + FACTOR),
    ("Relay-BP", "bb144", 0.002, "split_relay", "bsd_relay",
     "subsec:bb", FACTOR + r"\s+with\s+\\textsc\{Relay-BP\}"),
    ("BP+OSD+CS-10", "bb144", 0.002, "split_bposd", "bsd_bposd",
     "subsec:bb", FACTOR + r"\s+with\s+\\textsc\{BP\+OSD\+CS-10\}"),
]


def per_round(record):
    block_rate = record["errors"] / record["shots"]
    return -math.expm1(math.log1p(-block_rate) / record["rounds"])


def main():
    data = json.loads((ROOT / "data" / "merged_stats.json").read_text())
    records = {
        (r["circuit_key"], r["p"], r["decoder_key"]): r
        for r in data["accuracy"].values() if r["suite"] != "erasure"
    }
    tex = (ROOT / "paper" / "main.tex").read_text()
    for name, circuit, p, base, bsd, section, pattern in ROWS:
        section_text = tex.partition(r"\label{" + section + "}")[2]
        section_text = re.split(r"\\(?:sub)?section\{", section_text, maxsplit=1)[0]
        matches = re.findall(pattern, section_text)
        if len(matches) != 1:
            raise ValueError(f"Expected one {name} reduction for {circuit} in {section}; found {len(matches)}")
        published = matches[0]
        ratio = per_round(records[circuit, p, base]) / per_round(records[circuit, p, bsd])
        print(f"{name:14s} {circuit:12s} p = {p:g}   {ratio:.6f}x   manuscript {published}x")
        if f"{ratio:.1f}" != published:
            raise ValueError(f"The reported {name} reduction disagrees with the merged counts")


if __name__ == "__main__":
    main()
