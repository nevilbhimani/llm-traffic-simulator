"""
campaign.py
-----------
Sweeps over a grid of (arrival_rate, batch_size) configurations,
runs one simulation per configuration, and returns a dataframe of
per-configuration summary statistics.

This is the "50+ parameter configurations" referenced on the resume.
The sweep produces the raw material for:
    - K-means latency clustering
    - Knee-point detection on the throughput–P99 curve
    - Little's Law validation
"""

import itertools
import time

import numpy as np
import pandas as pd

from distribution_fitter import LognormalParams
from simulator import LLMServingSimulator, SimConfig


# ---------------------------------------------------------------------------
# Sweep axes
# ---------------------------------------------------------------------------

# Arrival rates (requests / second) — spans from light load to heavy overload
ARRIVAL_RATES = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 18, 22]

# Batch sizes: number of concurrent GPU slots (simpy.Resource capacity)
BATCH_SIZES = [1, 2, 4, 8, 16]

# 15 × 5 = 75 configurations total


# ---------------------------------------------------------------------------
# Result container for one (arrival_rate, batch_size) configuration
# ---------------------------------------------------------------------------

class ConfigResult:
    __slots__ = [
        "arrival_rate", "batch_size",
        "p50_ttft", "p95_ttft", "p99_ttft", "p999_ttft", "mean_ttft",
        "p50_e2e",  "p95_e2e",  "p99_e2e",  "mean_e2e",
        "throughput_rps", "mean_queue_depth", "mean_inflight",
        "utilization", "littles_law_error", "n_requests",
    ]

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


# ---------------------------------------------------------------------------
# Campaign runner
# ---------------------------------------------------------------------------

def run_campaign(input_len_params: LognormalParams,
                 output_len_params: LognormalParams,
                 prefill_rate: float,
                 decode_rate: float,
                 mean_service_time: float,
                 arrival_rates: list = ARRIVAL_RATES,
                 batch_sizes: list = BATCH_SIZES,
                 sim_duration: float = 600.0,
                 warmup_duration: float = 60.0,
                 stability_cap: float = 0.95,
                 verbose: bool = True) -> pd.DataFrame:
    """
    Run the full parameter sweep and return a tidy dataframe of results.

    Parameters
    ----------
    input_len_params  : Fitted log-normal for input token count.
    output_len_params : Fitted log-normal for output token count.
    prefill_rate      : GPU tokens/second during prefill phase.
    decode_rate       : GPU tokens/second during decode phase.
    mean_service_time : E[S] in seconds — used for pre-run stability check.
    stability_cap     : Skip configs where rho = lambda*E[S]/batch_size >= this.
                        M/G/1 requires rho < 1 for steady state. We cap at 0.95
                        so the queue settles within sim_duration. Unstable configs
                        produce meaningless transient statistics as the queue
                        grows without bound throughout the run.
    """
    configs = list(itertools.product(arrival_rates, batch_sizes))
    n_configs = len(configs)
    n_skipped = sum(1 for lam, bs in configs
                    if lam * mean_service_time / bs >= stability_cap)

    if verbose:
        print(f"[campaign] Starting sweep: {n_configs} configurations "
              f"({len(arrival_rates)} arrival rates x {len(batch_sizes)} batch sizes)")
        print(f"           sim_duration={sim_duration}s  warmup={warmup_duration}s  "
              f"stability_cap=rho<{stability_cap}")
        print(f"           Skipping {n_skipped} unstable configs (rho >= {stability_cap})")

    rows = []
    t_start = time.perf_counter()

    for idx, (lam, bs) in enumerate(configs):
        # Stability pre-check: M/G/1 requires rho = lambda*E[S]/c < 1.
        # Above stability_cap the queue grows without bound — never steady state.
        rho = lam * mean_service_time / bs
        if rho >= stability_cap:
            continue
        cfg = SimConfig(
            arrival_rate=lam,
            batch_size=bs,
            input_len_params=input_len_params,
            output_len_params=output_len_params,
            prefill_rate=prefill_rate,
            decode_rate=decode_rate,
            sim_duration=sim_duration,
            warmup_duration=warmup_duration,
            rng_seed=idx,
        )

        sim = LLMServingSimulator(cfg)
        records = sim.run()

        if len(records) < 10:
            continue

        result = _summarise(lam, bs, records, sim_duration, warmup_duration)
        rows.append(result)

        if verbose and (idx + 1) % 10 == 0:
            elapsed = time.perf_counter() - t_start
            eta = (n_configs - idx - 1) / ((idx + 1) / elapsed)
            print(f"  [{idx+1:3d}/{n_configs}]  λ={lam:5.1f}  bs={bs:2d}  "
                  f"p99_ttft={result.p99_ttft*1000:.0f}ms  "
                  f"util={result.utilization:.2f}  "
                  f"eta={eta:.0f}s")

    total = time.perf_counter() - t_start
    if verbose:
        print(f"[campaign] Done. {len(rows)} configs completed in {total:.1f}s")

    return pd.DataFrame([{s: getattr(r, s) for s in ConfigResult.__slots__}
                         for r in rows])


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _summarise(arrival_rate, batch_size, records, sim_duration, warmup_duration):
    ttfts = np.array([r.ttft for r in records])
    e2es  = np.array([r.e2e  for r in records])

    n = len(records)
    effective_duration = sim_duration - warmup_duration
    throughput = n / effective_duration

    # Little's Law predicted L = λ × W
    mean_inflight_littles = throughput * np.mean(e2es)

    # Direct measurement: sample how many requests are in-flight at 300 time points
    # spanning the middle 90% of the actual arrival window (avoids edge effects)
    arrive_times   = np.array([r.arrive_time for r in records])
    complete_times = arrive_times + e2es

    span = arrive_times.max() - arrive_times.min()
    if span > 0:
        t_lo = arrive_times.min() + 0.05 * span
        t_hi = arrive_times.max() - 0.05 * span
        sample_pts = np.linspace(t_lo, t_hi, 300)
        inflight_counts = np.array([
            np.sum((arrive_times <= t) & (complete_times > t))
            for t in sample_pts
        ])
        mean_inflight_direct = float(inflight_counts.mean())
    else:
        mean_inflight_direct = mean_inflight_littles

    # Little's Law relative error
    if mean_inflight_direct > 0:
        littles_error = abs(mean_inflight_littles - mean_inflight_direct) \
                        / mean_inflight_direct
    else:
        littles_error = float("nan")

    # Lq = λ × Wq  (mean number waiting, not being served)
    queue_waits = np.array([r.queue_wait for r in records])
    mean_queue_depth = throughput * float(np.mean(queue_waits))

    # GPU utilisation: total busy GPU-slot-seconds / total available slot-seconds
    total_service = sum(r.prefill_time + r.decode_time for r in records)
    total_capacity = batch_size * effective_duration
    utilization = min(total_service / total_capacity, 1.0)

    return ConfigResult(
        arrival_rate=arrival_rate,
        batch_size=batch_size,
        p50_ttft=float(np.percentile(ttfts, 50)),
        p95_ttft=float(np.percentile(ttfts, 95)),
        p99_ttft=float(np.percentile(ttfts, 99)),
        p999_ttft=float(np.percentile(ttfts, 99.9)),
        mean_ttft=float(np.mean(ttfts)),
        p50_e2e=float(np.percentile(e2es, 50)),
        p95_e2e=float(np.percentile(e2es, 95)),
        p99_e2e=float(np.percentile(e2es, 99)),
        mean_e2e=float(np.mean(e2es)),
        throughput_rps=throughput,
        mean_queue_depth=mean_queue_depth,
        mean_inflight=mean_inflight_direct,
        utilization=utilization,
        littles_law_error=littles_error,
        n_requests=n,
    )
