# Idle RSS: the vector graph's node_map left as zero pages

2026-12-09, M4 Mac mini (16 GB, macOS 26.6). Two builds from this checkout:
`main` is main at `a8fc62b`; `branch` is the same plus this change.

[2026-12-01](../2026-12-01-mac-m4-idle-rss/README.md) left one table out: the
vector graph's external → internal id map, `node_map`, 8 B × 600K slots
(4.6 MB), was filled with -1 at startup. It now stores the internal index + 1,
with 0 for "no node", so it comes zeroed from `zalloc_large` and stays zero
pages until vectors arrive. The index file keeps the old encoding (internal
index or -1); save and load convert.

`../2026-12-01-mac-m4-idle-rss/measure.sh main=<bin> branch=<bin>`: RSS 20 s
after PING answers, no data, `-w 1 --no-wal --no-auto-detect --no-auto-embed`,
the two builds interleaved, 3 rounds (`profile_rss.txt`). Median:

| Profile | main | branch |
|---|---:|---:|
| kv | 16.5 MB | 16.4 MB |
| vector | 21.1 MB | 16.5 MB |
| ai | 21.1 MB | 16.6 MB |
| full | 21.1 MB | 16.5 MB |

The `kv` profile builds a 1-element graph, so it does not change. One start in
three reads about 4 MB more on either build (main's round-3 `vector` and `ai`
rows, the branch's round-3 `full` row), as on 2026-12-01.
