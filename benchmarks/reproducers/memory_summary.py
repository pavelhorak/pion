#!/usr/bin/env python3
"""Tabulate memory_per_key.py runs: the median of every repeat, one table per THP mode.

    python3 benchmarks/reproducers/memory_summary.py <log>... [--order "name1,name2,..."]

Reads the `SUMMARY` lines memory_per_key.py prints. A cell is the data the keys
added (loaded RSS less idle RSS) with bytes per key, as the median over the
repeats of that configuration; the last row of each table is idle RSS. Columns
keep `--order` (substrings of the run names), then any name not listed.
"""
import collections
import statistics
import sys

args = sys.argv[1:]
order = []
if "--order" in args:
    i = args.index("--order")
    order = [o for o in args[i + 1].split(",") if o]
    del args[i:i + 2]

runs = collections.defaultdict(list)  # (thp, name, n, vb) -> [(idle, loaded)]
platforms = set()
allocators = {}
for path in args:
    with open(path, errors="replace") as f:
        for line in f:
            if not line.startswith("SUMMARY\t"):
                continue
            _, name, plat, thp, n, vb, r0, r1, alloc = line.rstrip("\n").split("\t")
            platforms.add(plat)
            allocators[name] = alloc
            runs[(thp, name, int(n), int(vb))].append((int(r0), int(r1)))


def rank(name):
    for i, o in enumerate(order):
        if o in name:
            return (i, name)
    return (len(order), name)


MB = 2 ** 20
print(f"Platform: {', '.join(sorted(platforms))}. Cells: data = loaded RSS - idle RSS, median of the repeats (n).\n")
for thp in sorted({k[0] for k in runs}):
    names = sorted({k[1] for k in runs if k[0] == thp}, key=rank)
    sizes = sorted({(k[3], k[2]) for k in runs if k[0] == thp}, key=lambda s: (-s[0], s[1]))
    print(f"### THP `{thp}`\n")
    print("| keys x value | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(names))
    idle = {nm: [] for nm in names}
    for vb, n in sizes:
        cells = []
        for nm in names:
            r = runs.get((thp, nm, n, vb))
            if not r:
                cells.append("")
                continue
            idle[nm] += [a for a, _ in r]
            d = statistics.median(b - a for a, b in r)
            cells.append(f"{d / MB:.1f} MB ({d / n:.0f} B/key, n={len(r)})")
        print(f"| {n:,} x {vb} B | " + " | ".join(cells) + " |")
    print("| idle RSS | " + " | ".join(
        f"{statistics.median(idle[nm]) / MB:.1f} MB" if idle[nm] else "" for nm in names) + " |")
    print()
alloc = {nm: a for nm, a in allocators.items() if a != "-"}
if alloc:
    print("Allocators reported by INFO memory: " + ", ".join(f"{k} = {v}" for k, v in sorted(alloc.items())))
