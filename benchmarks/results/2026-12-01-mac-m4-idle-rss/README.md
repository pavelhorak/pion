# Idle RSS: startup-zeroed tables left as zero pages

2026-12-01, M4 Mac mini (16 GB, macOS 26.6). Two builds from this checkout:
`main` is main at `192f39b` (1.1.6 plus the pionlite publishing changes, no
engine change since the release); `branch` is the same plus this change.

## What was resident at idle

`vmmap -summary` of an idle 1.1.6 server, one worker, `--no-wal`
(`vmmap_summary_1.1.6_*.txt`): 38.2 MB of dirty `VM_ALLOCATE` with the
default profile, 11.2 MB with `--profile kv`. The allocation stacks
(`MallocStackLogging=1`, `malloc_history <pid> <region>`) and the call sites'
sizes put most of it in tables written with zeros at startup:

| Table | Bytes | Built by | Profiles |
|---|---:|---|---|
| slot -> key map (`hk_keys_buf`), 32 B x 600K slots | 19.2 MB | `main()` | vector, ai, full |
| vector tombstones (`vec_dead`), 1 B x 600K | 0.6 MB | `main()` | vector, ai, full |
| V-store snapshot tables (256 sessions x 16 snapshots x 80 layers) and per-slot tables | ~6 MB | `VStoreIndex`, built by every server | all |
| `node_locks` 4 B, `visited_epoch` 2 B, deleted bitset, x 600K | 3.6 MB | `HNSWGraph` | vector, ai, full |
| `node_map`, 8 B x 600K, filled with -1 | 4.6 MB | `HNSWGraph` | vector, ai, full (not changed) |

The first four start at zero, so they are now mapped from the OS
(`zalloc`; `zalloc_large` for the graph, whose small per-attention-layer
instances stay on the heap) and a page becomes resident only when written.
`node_map` starts at -1 and is left for a separate change.

With the change (`vmmap_summary_branch_*.txt`): dirty `VM_ALLOCATE` 9.9 MB
(default) and 5.3 MB (kv).

## Idle RSS per profile

`measure.sh main=<bin> branch=<bin>`: RSS 20 s after PING answers, no data,
`-w 1 --no-wal --no-auto-detect --no-auto-embed`, the two builds interleaved,
3 rounds (`profile_rss.txt`). Median:

| Profile | main | branch |
|---|---:|---:|
| kv | 22.5 MB | 16.5 MB |
| vector | 49.5 MB | 21.1 MB |
| ai | 49.5 MB | 21.1 MB |
| full | 49.5 MB | 21.1 MB |

One start in three of either build reads about 4 MB more (25.1 / 53.4 MB),
as before.

## Instructions per command

`ipo.py <bin> 1 3`: the server's retired instructions per GET / SET / MSET on
one loaded key, idle rate subtracted, median of 3, the builds interleaved
twice (`instructions_per_op.txt`). Within 0.5% of each other on every row
(GET 3,123-3,128 against 3,128-3,133; SET 3,451 against 3,452-3,459; MSET
6,550-6,553 against 6,544-6,573): the change only touches startup.
