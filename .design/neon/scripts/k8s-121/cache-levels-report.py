#!/usr/bin/env python3
"""Turn two cache-levels snapshots into a per-level hit/miss table.

  cache-levels-report.py <before> <after> [label]
"""
import pathlib
import sys


def load(path):
    d, buckets = {}, {}
    for line in pathlib.Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        if parts[0] == "bucket":
            le = parts[1]
            try:
                bound = float(le)
            except ValueError:            # le="+Inf"
                bound = float("inf")
            count = int(parts[2]) if len(parts) > 2 else 0
            buckets[bound] = count
        else:
            try:
                d[parts[0]] = int(float(parts[1]))
            except ValueError:
                pass
    return d, buckets


def main():
    before, after = sys.argv[1], sys.argv[2]
    label = sys.argv[3] if len(sys.argv) > 3 else ""
    b, bb = load(before)
    a, ab = load(after)

    def delta(k):
        return a.get(k, 0) - b.get(k, 0)

    hits, misses = delta("vsc_page_cache_hits_total"), delta("vsc_page_cache_misses_total")
    pages = delta("vsc_pagestream_pages_requested_total")
    visits = delta("vsc_layer_visits_total")
    remote = delta("vsc_layer_remote_fetches_total")
    rd_sum, rd_cnt = delta("layer_read_seconds_sum"), delta("layer_read_seconds_count")
    h_hit, h_read = delta("heap_blks_hit"), delta("heap_blks_read")
    i_hit, i_read = delta("idx_blks_hit"), delta("idx_blks_read")

    def rate(x, total):
        return f"{100.0 * x / total:.1f}%" if total else "n/a"

    # L1: Neon's own local-file-cache counters, exported by the neon extension
    lfc_hits, lfc_misses = delta("lfc_hits"), delta("lfc_misses")

    qs = sorted(ab)
    def quantile(q):
        if rd_cnt == 0 or not qs:
            return float("nan")
        target = q * rd_cnt
        for le in qs:
            if ab[le] - bb.get(le, 0) >= target:
                return le
        return qs[-1]

    print(f"\n  cache levels — {label}")
    print(f"  {'level':<34}{'hits':>12}{'misses':>12}{'hit rate':>10}")
    print(f"  {'-' * 34}{'-' * 12}{'-' * 12}{'-' * 10}")
    print(f"  {'L0 shared_buffers (heap)':<34}{h_hit:>12}{h_read:>12}{rate(h_hit, h_hit + h_read):>10}")
    print(f"  {'L0 shared_buffers (index)':<34}{i_hit:>12}{i_read:>12}{rate(i_hit, i_hit + i_read):>10}")
    print(f"  {'L1 compute LFC':<34}{lfc_hits:>12}{lfc_misses:>12}{rate(lfc_hits, lfc_hits + lfc_misses):>10}")
    print(f"  {'L2 pageserver page cache':<34}{hits:>12}{misses:>12}{rate(hits, hits + misses):>10}")
    print(f"  {'L3 layer reads (visits)':<34}{'-':>12}{visits:>12}{'':>10}")
    print(f"  {'L4 remote-storage fetches':<34}{'-':>12}{remote:>12}{'':>10}")
    print(f"\n  pages requested from the pageserver : {pages}")
    print(f"  LFC misses (compute side)          : {lfc_misses}"
          + (f"   (page-service requests / LFC misses = {pages / lfc_misses:.2f})" if lfc_misses else ""))
    print(f"  page-cache lookups                 : {hits + misses}")
    if pages:
        print(f"  layer visits per page              : {visits / pages:.2f}")
    if hits + misses:
        print(f"  layer visits per page-cache miss   : {visits / misses:.2f}" if misses else "")
    if rd_cnt:
        print(f"  layer read latency p50/p90/p99     : "
              f"{quantile(.5) * 1e6:.0f} / {quantile(.9) * 1e6:.0f} / {quantile(.99) * 1e6:.0f} us"
              f"   (n={rd_cnt}, mean {rd_sum / rd_cnt * 1e6:.0f} us)")


main()
