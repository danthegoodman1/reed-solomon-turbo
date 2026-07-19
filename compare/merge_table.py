#!/usr/bin/env python3
"""Merge the Go and turbo benchmark raw outputs into one markdown table.

Input files contain section headers like
`== klauspost/reedsolomon default (auto goroutines) ==` followed by lines:
  `  4+2 shard=16MB encode      min   1.657ms  med   1.762ms     38.08 GB/s`
Rows are keyed by "<config> <op>"; one column per (file, section) source.
The 4KB rows also publish the hot-loop min next to the median.
"""

import re
import sys
from pathlib import Path

LINE = re.compile(r"^\s+(.+?)\s{2,}min\s+(\S+)\s+med\s+(\S+)\s+([\d.]+)\s+GB/s\s*$")
HEADER = re.compile(r"^==\s*(.+?)\s*==$")

SHORT = {
    "klauspost/reedsolomon default (auto goroutines)": "Go default",
    "klauspost/reedsolomon single goroutine": "Go 1-thread",
    "reed-solomon-turbo default": "turbo default",
    "reed-solomon-turbo single-thread": "turbo 1-thread",
}


def short_name(header: str) -> str:
    return SHORT.get(header, header)


def main(paths: list[str]) -> None:
    columns: list[str] = []  # ordered source names
    rows: dict[str, dict[str, str]] = {}  # row key -> {source: "med (GB/s)"}
    row_order: list[str] = []

    for path in paths:
        source = None
        for line in Path(path).read_text().splitlines():
            h = HEADER.match(line.strip())
            if h:
                source = short_name(h.group(1))
                if source not in columns:
                    columns.append(source)
                continue
            m = LINE.match(line)
            if not (m and source):
                continue
            name, tmin, med, gbs = m.groups()
            if name not in rows:
                rows[name] = {}
                row_order.append(name)
            cell = f"{med} ({gbs})"
            if "4KB" in name:  # publish the hot-cache min next to the median
                cell += f", min {tmin}"
            rows[name][source] = cell

    print("| Benchmark (median, GB/s; 4KB rows also min) | " + " | ".join(columns) + " |")
    print("|" + " --- |" * (len(columns) + 1))
    for name in row_order:
        cells = [rows[name].get(c, "—") for c in columns]
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: merge_table.py raw-*.txt")
    main(sys.argv[1:])
