from __future__ import annotations

import argparse
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

from kmem.storage import KnowledgeStore
from kmem.vector_index import NumpyVectorIndex, SqliteVecIndex, sqlite_vec_status


def _rss_mb() -> float:
    try:
        status = Path("/proc/self/status").read_text(encoding="utf-8")
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return kb / 1024.0
    except OSError:
        pass
    return 0.0


def run_benchmark(counts: list[int], dim: int) -> None:
    import random

    rng = random.Random(42)
    vec_ok, vec_msg = sqlite_vec_status()
    print(f"dim={dim} | sqlite-vec={vec_ok} ({vec_msg})")

    for count in counts:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "bench.db"
            store = KnowledgeStore(db_path)
            raw_q = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            q_norm = sum(x * x for x in raw_q) ** 0.5
            q_vec = [x / q_norm for x in raw_q]

            t_insert0 = time.perf_counter()
            for i in range(count):
                path = f"bench/d{i // 100}/n{i}"
                node = store.put(path, "inline", f"Note {i}", content=f"Body {i}")
                v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
                vn = sum(x * x for x in v) ** 0.5
                packed = struct.pack(f"<{dim}f", *(x / vn for x in v))
                store.replace_chunk_vectors(
                    path, "bench-model", dim, node.content_hash, [(0, f"Body {i}", packed)]
                )
            insert_s = time.perf_counter() - t_insert0

            np_idx = NumpyVectorIndex(store)
            t0 = time.perf_counter()
            for _ in range(10):
                np_idx.search(q_vec, "bench-model", top_k=10, min_score=-1.0)
            np_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0

            sv_info = "n/a"
            if vec_ok:
                sv_idx = SqliteVecIndex(store)
                sv_idx.search(q_vec, "bench-model", top_k=10, min_score=-1.0)
                t1 = time.perf_counter()
                for _ in range(10):
                    sv_idx.search(q_vec, "bench-model", top_k=10, min_score=-1.0)
                sv_ms = ((time.perf_counter() - t1) / 10.0) * 1000.0
                sv_info = f"{sv_ms:.2f}ms"

            size_mb = db_path.stat().st_size / (1024 * 1024)
            print(
                f"chunks={count:>6} | db={size_mb:5.1f}MB | rss={_rss_mb():5.1f}MB | "
                f"seed={insert_s:4.2f}s | numpy_avg={np_ms:6.2f}ms | sqlite_vec_avg={sv_info}"
            )
            store.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark kmem vector search scaling.")
    parser.add_argument("--counts", default="1000,10000", help="Comma-separated chunk counts")
    parser.add_argument("--dim", type=int, default=384, help="Vector dimension (384 or 768)")
    args = parser.parse_args()
    counts = [int(c.strip()) for c in args.counts.split(",") if c.strip()]
    run_benchmark(counts, dim=args.dim)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
