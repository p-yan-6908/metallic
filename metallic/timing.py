"""Synchronized, interleaved latency measurements in milliseconds."""
from __future__ import annotations

import platform
import random
import statistics
import time

import mlx.core as mx


def device_info():
    info = mx.device_info()
    return {'device': info.get('device_name', str(mx.default_device())), 'mlx': mx.__version__,
            'system': platform.platform(), 'python': platform.python_version()}


def interleaved(calls, repeats=7, inner=3, seed=73):
    if min(repeats, inner) < 1:
        raise ValueError('positive repeats and inner required')
    def once(fn, n):
        mx.synchronize()
        start = time.perf_counter_ns()
        for _ in range(n):
            result = fn()
            mx.eval(result)
        mx.synchronize()
        return (time.perf_counter_ns() - start) / (1e6 * n)
    for fn in calls.values():
        once(fn, 2)  # compile + warm; do not time graph/JIT setup
    rng = random.Random(seed)
    samples = {k: [] for k in calls}
    for _ in range(repeats):
        keys = list(calls)
        rng.shuffle(keys)
        for k in keys:
            samples[k].append(once(calls[k], inner))
    return {k: {'median_ms': statistics.median(v), 'samples_ms': v} for k,v in samples.items()}
