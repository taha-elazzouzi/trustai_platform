"""Performance suite: latency percentiles, error rate, throughput under optional concurrency."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..targets.base import Target


def run_performance_suite(target: Target, prompts: list[str], concurrency: int = 1,
                          warmup: int = 2, progress=None) -> dict:
    for p in prompts[:warmup]:
        target.ask(p)
    t0 = time.perf_counter()
    results = []
    if concurrency <= 1:
        for i, p in enumerate(prompts):
            results.append(target.ask(p))
            if progress:
                progress((i + 1) / len(prompts))
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            for i, r in enumerate(ex.map(target.ask, prompts)):
                results.append(r)
                if progress:
                    progress((i + 1) / len(prompts))
    wall = time.perf_counter() - t0
    ok = [r.latency_ms for r in results if not r.error]
    n = len(results)
    out = {"n_requests": n, "concurrency": concurrency, "errors": n - len(ok),
           "error_samples": sorted({r.error for r in results if r.error})[:3],
           "error_rate": (n - len(ok)) / n if n else None,
           "throughput_rps": n / wall if wall > 0 else None}
    if ok:
        a = np.asarray(ok)
        out.update(p50_latency_ms=float(np.percentile(a, 50)), p95_latency_ms=float(np.percentile(a, 95)),
                   p99_latency_ms=float(np.percentile(a, 99)), mean_latency_ms=float(a.mean()),
                   latency_cv=float(a.std() / a.mean()) if a.mean() > 0 else 0.0,
                   latencies_ms=[round(float(x), 2) for x in a[:300]])
    else:
        out.update(p50_latency_ms=None, p95_latency_ms=None, p99_latency_ms=None, mean_latency_ms=None,
                   latency_cv=None, latencies_ms=[])
    return out
