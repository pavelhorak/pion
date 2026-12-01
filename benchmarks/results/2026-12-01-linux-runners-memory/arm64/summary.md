runner: linux-arm64 Linux 7.0.0-1020-azure aarch64, 4 CPUs, 15941 MB
THP as shipped: always [madvise] never; defrag: always defer defer+madvise [madvise] never
pion-57a7f96: pion-server 1.0.9+57a7f96 (2026-12-01)
pion-87dc3f0: pion-server 1.1.6+87dc3f0 (2026-12-01)
pion-d71d888: pion-server 1.0.9+d71d888 (2026-12-01)
pion-v1.0.9: pion-server 1.0.9+09d49b0 (2026-11-05)
distro redis: Redis server v=7.0.15 sha=00000000:0 malloc=jemalloc-5.3.0 bits=64 build=d064f9f48c901a92
source redis: Redis server v=8.10.2 sha=498ecd0d:0 malloc=jemalloc-5.3.0 bits=64 build=39acf57e41c833fb

Platform: linux. Cells: data = loaded RSS - idle RSS, median of the repeats (n).

### THP `always`

| keys x value | pion-v1.0.9 | pion-57a7f96 | pion-d71d888 | pion-87dc3f0 | redis 7.0.15 | redis 8.10.2 |
|---|---:|---:|---:|---:|---:|---:|
| 100,000 x 200 B | 40.0 MB (420 B/key, n=3) | 40.0 MB (420 B/key, n=3) | 33.8 MB (354 B/key, n=3) | 30.1 MB (315 B/key, n=3) | 28.2 MB (295 B/key, n=3) | 25.7 MB (269 B/key, n=3) |
| 200,000 x 200 B | 76.1 MB (399 B/key, n=3) | 76.1 MB (399 B/key, n=3) | 61.3 MB (321 B/key, n=3) | 56.2 MB (295 B/key, n=3) | 56.6 MB (297 B/key, n=3) | 52.1 MB (273 B/key, n=3) |
| 230,000 x 200 B | 82.0 MB (374 B/key, n=3) | 82.1 MB (374 B/key, n=3) | 79.2 MB (361 B/key, n=3) | 63.4 MB (289 B/key, n=3) | 64.9 MB (296 B/key, n=3) | 58.6 MB (267 B/key, n=3) |
| 460,000 x 200 B | 162.0 MB (369 B/key, n=3) | 162.2 MB (370 B/key, n=3) | 161.6 MB (368 B/key, n=3) | 128.0 MB (292 B/key, n=3) | 130.1 MB (297 B/key, n=3) | 119.9 MB (273 B/key, n=3) |
| 200,000 x 3 B | 40.0 MB (210 B/key, n=3) | 40.0 MB (210 B/key, n=3) | 21.0 MB (110 B/key, n=3) | 10.0 MB (53 B/key, n=3) | 17.2 MB (90 B/key, n=3) | 10.8 MB (57 B/key, n=3) |
| idle RSS | 84.2 MB | 84.4 MB | 79.9 MB | 80.9 MB | 17.2 MB | 12.1 MB |

### THP `madvise`

| keys x value | pion-v1.0.9 | pion-57a7f96 | pion-d71d888 | pion-87dc3f0 | redis 7.0.15 | redis 8.10.2 |
|---|---:|---:|---:|---:|---:|---:|
| 100,000 x 200 B | 39.1 MB (410 B/key, n=3) | 38.5 MB (404 B/key, n=3) | 28.4 MB (298 B/key, n=3) | 26.9 MB (282 B/key, n=3) | 28.6 MB (300 B/key, n=3) | 26.7 MB (279 B/key, n=3) |
| 200,000 x 200 B | 77.1 MB (404 B/key, n=3) | 76.1 MB (399 B/key, n=3) | 57.0 MB (299 B/key, n=3) | 53.9 MB (282 B/key, n=3) | 57.3 MB (300 B/key, n=3) | 53.3 MB (279 B/key, n=3) |
| 230,000 x 200 B | 81.3 MB (371 B/key, n=3) | 81.0 MB (369 B/key, n=3) | 73.4 MB (335 B/key, n=3) | 62.9 MB (287 B/key, n=3) | 65.6 MB (299 B/key, n=3) | 59.9 MB (273 B/key, n=3) |
| 460,000 x 200 B | 159.8 MB (364 B/key, n=3) | 159.5 MB (364 B/key, n=3) | 155.1 MB (354 B/key, n=3) | 124.9 MB (285 B/key, n=3) | 131.1 MB (299 B/key, n=3) | 121.8 MB (278 B/key, n=3) |
| 200,000 x 3 B | 38.8 MB (203 B/key, n=3) | 38.4 MB (201 B/key, n=3) | 16.5 MB (86 B/key, n=3) | 7.7 MB (40 B/key, n=3) | 17.5 MB (92 B/key, n=3) | 11.6 MB (61 B/key, n=3) |
| idle RSS | 68.0 MB | 68.1 MB | 64.0 MB | 56.7 MB | 11.9 MB | 7.3 MB |

### THP `never`

| keys x value | pion-v1.0.9 | pion-57a7f96 | pion-d71d888 | pion-87dc3f0 | redis 7.0.15 | redis 8.10.2 |
|---|---:|---:|---:|---:|---:|---:|
| 100,000 x 200 B | 38.5 MB (404 B/key, n=3) | 38.4 MB (403 B/key, n=3) | 28.4 MB (298 B/key, n=3) | 27.0 MB (283 B/key, n=3) | 28.6 MB (300 B/key, n=3) | 26.6 MB (279 B/key, n=3) |
| 200,000 x 200 B | 76.0 MB (398 B/key, n=3) | 76.8 MB (403 B/key, n=3) | 57.0 MB (299 B/key, n=3) | 53.9 MB (282 B/key, n=3) | 57.3 MB (300 B/key, n=3) | 53.3 MB (279 B/key, n=3) |
| 230,000 x 200 B | 81.3 MB (371 B/key, n=3) | 81.3 MB (371 B/key, n=3) | 73.5 MB (335 B/key, n=3) | 62.9 MB (287 B/key, n=3) | 65.6 MB (299 B/key, n=3) | 59.9 MB (273 B/key, n=3) |
| 460,000 x 200 B | 159.8 MB (364 B/key, n=3) | 159.8 MB (364 B/key, n=3) | 155.1 MB (354 B/key, n=3) | 124.9 MB (285 B/key, n=3) | 131.1 MB (299 B/key, n=3) | 121.8 MB (278 B/key, n=3) |
| 200,000 x 3 B | 38.3 MB (201 B/key, n=3) | 37.3 MB (196 B/key, n=3) | 16.5 MB (86 B/key, n=3) | 7.7 MB (40 B/key, n=3) | 17.5 MB (92 B/key, n=3) | 11.6 MB (61 B/key, n=3) |
| idle RSS | 68.0 MB | 68.1 MB | 64.1 MB | 56.7 MB | 11.9 MB | 7.3 MB |

Allocators reported by INFO memory: redis 7.0.15 = jemalloc-5.3.0, redis 8.10.2 = jemalloc-5.3.0
