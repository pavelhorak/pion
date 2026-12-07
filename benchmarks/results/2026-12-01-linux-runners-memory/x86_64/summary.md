runner: linux-x86_64 Linux 7.0.0-1020-azure x86_64, 4 CPUs, 15983 MB
THP as shipped: always [madvise] never; defrag: always defer defer+madvise [madvise] never
pion-57a7f96: pion-server 1.0.9+57a7f96 (2026-12-01)
pion-87dc3f0: pion-server 1.1.6+87dc3f0 (2026-12-01)
pion-d71d888: pion-server 1.0.9+d71d888 (2026-12-01)
pion-v1.0.9: pion-server 1.0.9+09d49b0 (2026-11-05)
distro redis: Redis server v=7.0.15 sha=00000000:0 malloc=jemalloc-5.3.0 bits=64 build=d064f9f48c901a92
source redis: Redis server v=8.10.2 sha=498ecd0d:0 malloc=jemalloc-5.3.0 bits=64 build=ccb03cd072af25ae

Platform: linux. Cells: data = loaded RSS - idle RSS, median of the repeats (n).

### THP `always`

| keys x value | pion-v1.0.9 | pion-57a7f96 | pion-d71d888 | pion-87dc3f0 | redis 7.0.15 | redis 8.10.2 |
|---|---:|---:|---:|---:|---:|---:|
| 100,000 x 200 B | 40.0 MB (420 B/key, n=3) | 40.0 MB (420 B/key, n=3) | 33.4 MB (350 B/key, n=3) | 30.6 MB (320 B/key, n=3) | 28.0 MB (294 B/key, n=3) | 25.7 MB (269 B/key, n=3) |
| 200,000 x 200 B | 76.0 MB (399 B/key, n=3) | 76.0 MB (399 B/key, n=3) | 61.7 MB (323 B/key, n=3) | 54.1 MB (284 B/key, n=3) | 56.5 MB (296 B/key, n=3) | 52.1 MB (273 B/key, n=3) |
| 230,000 x 200 B | 82.0 MB (374 B/key, n=3) | 82.0 MB (374 B/key, n=3) | 77.1 MB (352 B/key, n=3) | 63.5 MB (289 B/key, n=3) | 64.7 MB (295 B/key, n=3) | 58.6 MB (267 B/key, n=3) |
| 460,000 x 200 B | 162.1 MB (369 B/key, n=3) | 162.3 MB (370 B/key, n=3) | 161.2 MB (368 B/key, n=3) | 127.8 MB (291 B/key, n=3) | 132.2 MB (301 B/key, n=3) | 119.9 MB (273 B/key, n=3) |
| 200,000 x 3 B | 40.0 MB (210 B/key, n=3) | 40.0 MB (210 B/key, n=3) | 21.7 MB (114 B/key, n=3) | 8.6 MB (45 B/key, n=3) | 18.6 MB (98 B/key, n=3) | 10.8 MB (57 B/key, n=3) |
| idle RSS | 85.3 MB | 85.5 MB | 81.0 MB | 79.3 MB | 17.8 MB | 13.3 MB |

### THP `madvise`

| keys x value | pion-v1.0.9 | pion-57a7f96 | pion-d71d888 | pion-87dc3f0 | redis 7.0.15 | redis 8.10.2 |
|---|---:|---:|---:|---:|---:|---:|
| 100,000 x 200 B | 38.5 MB (404 B/key, n=3) | 38.5 MB (404 B/key, n=3) | 28.4 MB (298 B/key, n=3) | 26.9 MB (283 B/key, n=3) | 28.8 MB (302 B/key, n=3) | 26.6 MB (279 B/key, n=3) |
| 200,000 x 200 B | 76.9 MB (403 B/key, n=3) | 76.0 MB (399 B/key, n=3) | 57.0 MB (299 B/key, n=3) | 53.8 MB (282 B/key, n=3) | 57.6 MB (302 B/key, n=3) | 53.3 MB (279 B/key, n=3) |
| 230,000 x 200 B | 81.3 MB (371 B/key, n=3) | 80.9 MB (369 B/key, n=3) | 73.4 MB (335 B/key, n=3) | 62.9 MB (287 B/key, n=3) | 65.9 MB (301 B/key, n=3) | 59.9 MB (273 B/key, n=3) |
| 460,000 x 200 B | 159.8 MB (364 B/key, n=3) | 160.3 MB (366 B/key, n=3) | 155.1 MB (354 B/key, n=3) | 124.8 MB (285 B/key, n=3) | 133.9 MB (305 B/key, n=3) | 121.8 MB (278 B/key, n=3) |
| 200,000 x 3 B | 38.4 MB (201 B/key, n=3) | 39.2 MB (205 B/key, n=3) | 16.5 MB (87 B/key, n=3) | 7.7 MB (40 B/key, n=3) | 19.5 MB (102 B/key, n=3) | 11.6 MB (61 B/key, n=3) |
| idle RSS | 68.8 MB | 69.0 MB | 65.0 MB | 57.8 MB | 13.1 MB | 8.4 MB |

### THP `never`

| keys x value | pion-v1.0.9 | pion-57a7f96 | pion-d71d888 | pion-87dc3f0 | redis 7.0.15 | redis 8.10.2 |
|---|---:|---:|---:|---:|---:|---:|
| 100,000 x 200 B | 38.6 MB (405 B/key, n=3) | 38.5 MB (404 B/key, n=3) | 28.4 MB (298 B/key, n=3) | 26.9 MB (283 B/key, n=3) | 28.8 MB (302 B/key, n=3) | 26.7 MB (280 B/key, n=3) |
| 200,000 x 200 B | 77.0 MB (404 B/key, n=3) | 76.5 MB (401 B/key, n=3) | 57.0 MB (299 B/key, n=3) | 53.9 MB (283 B/key, n=3) | 57.6 MB (302 B/key, n=3) | 53.3 MB (279 B/key, n=3) |
| 230,000 x 200 B | 81.9 MB (373 B/key, n=3) | 80.8 MB (369 B/key, n=3) | 73.4 MB (335 B/key, n=3) | 62.8 MB (286 B/key, n=3) | 65.9 MB (301 B/key, n=3) | 59.9 MB (273 B/key, n=3) |
| 460,000 x 200 B | 160.1 MB (365 B/key, n=3) | 160.4 MB (366 B/key, n=3) | 155.1 MB (354 B/key, n=3) | 124.9 MB (285 B/key, n=3) | 133.9 MB (305 B/key, n=3) | 121.8 MB (278 B/key, n=3) |
| 200,000 x 3 B | 38.8 MB (203 B/key, n=3) | 37.5 MB (197 B/key, n=3) | 16.6 MB (87 B/key, n=3) | 7.7 MB (40 B/key, n=3) | 19.5 MB (102 B/key, n=3) | 11.6 MB (61 B/key, n=3) |
| idle RSS | 68.7 MB | 69.0 MB | 65.0 MB | 57.7 MB | 13.2 MB | 8.4 MB |

Allocators reported by INFO memory: redis 7.0.15 = jemalloc-5.3.0, redis 8.10.2 = jemalloc-5.3.0
