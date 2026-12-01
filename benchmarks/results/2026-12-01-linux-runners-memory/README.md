# What a key costs on Linux: Pion against Redis on jemalloc

2026-12-01, GitHub's `ubuntu-24.04` (x86-64) and `ubuntu-24.04-arm` (arm64)
runners, 4 CPUs and 16 GB each, run by `.github/workflows/linux-memory.yml`.
Memory only: a runner is not a machine for throughput.

Every earlier per-key number came from macOS, where Redis runs on libc malloc.
Here Redis runs on jemalloc 5.3 (the distro's 7.0.15 and 8.10.2 built from
source), and each THP mode is measured: `madvise` (as Ubuntu ships it), `never`,
and `always` (as RHEL-family distros ship it).

Pion: 1.0.9 (the release tarball); `57a7f96` (main before the 7/8 load factor
and mapped tables); `d71d888` (after them); `87dc3f0` (the 1.1.6 engine:
pointer slots and small containers; the commits after `192f39b` touch only
this workflow). Every Pion runs `-w 1 --no-wal`.

`benchmarks/reproducers/memory_per_key.py` loads `k:<n>` keys with values of a
fixed size, 1,000 per pipeline. A cell is RSS loaded less RSS idle, median of
3 runs; `<arch>/summary.md` has every table, `<arch>/thp-*.txt` the runs, with
`/proc/<pid>/smaps_rollup` idle and loaded.

## THP `madvise` (Ubuntu's default), x86-64

| keys x value | 1.0.9 | 1.1.6 engine | Redis 7.0.15 | Redis 8.10.2 |
|---|---:|---:|---:|---:|
| 100,000 x 200 B | 404 B/key | 283 B/key | 302 B/key | 279 B/key |
| 200,000 x 200 B | 403 B/key | 282 B/key | 302 B/key | 279 B/key |
| 230,000 x 200 B | 371 B/key | 287 B/key | 301 B/key | 273 B/key |
| 460,000 x 200 B | 364 B/key | 285 B/key | 305 B/key | 278 B/key |
| 200,000 x 3 B | 201 B/key | 40 B/key | 102 B/key | 61 B/key |
| idle RSS | 68.8 MB | 57.8 MB | 13.1 MB | 8.4 MB |

arm64 reads the same to within 1% on every Pion and Redis 8.10 cell; its
Redis 7.0.15 reads up to 2% lower with 200-byte values and 10% lower with
3-byte values. `never` matches `madvise` to within
0.2 MB.

## What it says

- **With 200-byte values a key costs Pion 282-287 bytes, against 273-279 on
  Redis 8.10 with jemalloc: 1-5% more.** On macOS, against Redis 8.10 on libc
  malloc, Pion cost less (241-249 against 281-292). What moves is Pion, not
  Redis: Redis 8.10 costs ~280 bytes on both platforms, Pion's 1.1.6 engine
  ~245 on macOS and ~285 here. Why (Mojo's tcmalloc on Linux, or how each
  kernel counts RSS) is not measured here.
- Against Ubuntu's own Redis 7.0.15, Pion costs 5-7% less.
- With 3-byte values Pion costs 40 bytes a key, against 61 (Redis 8.10) and 102
  (Redis 7.0).
- Idle RSS: Pion 57.8 MB, Redis 8.10 8.4 MB.
- **THP `always` costs Pion and not Redis.** Redis turns THP off for itself
  (`disable-thp yes`); Pion does not, and with `always` its idle RSS is 79-81 MB
  and a 200-byte key 284-320 bytes (x86-64). Redis 8.10: 267-273 bytes and
  12-13 MB idle.
- Each step of the keyspace work shows on Linux as on macOS: `d71d888` (load
  factor, mapped tables) and the pointer slots each lower the cost.
