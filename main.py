"""
main.py
-------
End-to-end entry point for the LLM Serving Traffic Simulator.

Pipeline
--------
    1. Load trace (real Azure CSV or synthetic fallback)
    2. Fit log-normal distributions to input/output token counts
    3. Fit exponential to inter-arrival times, verify Poisson assumption
    4. Print M/G/1 P-K theoretical prediction as a sanity check
    5. Run 75-configuration campaign sweep (15 λ × 5 batch sizes)
    6. Validate Little's Law across all configurations
    7. Cluster latency profiles with K-means (k=3)
    8. Detect knee-points on throughput–P99 curves per batch size
    9. Produce and save all seven diagnostic plots

Usage
-----
    python main.py                                      # synthetic data
    python main.py --trace AzureLLMInferenceTrace_conv.csv
    python main.py --trace AzureLLMInferenceTrace_code.csv \\
                   --trace-type coding --slo-ms 350
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

from trace_loader        import load_trace
from distribution_fitter import fit_lognormal, fit_exponential
from campaign            import run_campaign
from analysis            import (cluster_latency_profiles,
                                  find_knee_points,
                                  validate_littles_law,
                                  compute_inertia_curve)
from visualizer          import (plot_token_distributions,
                                  plot_interarrival_distribution,
                                  plot_throughput_latency,
                                  plot_kmeans_clusters,
                                  plot_elbow_curve,
                                  plot_littles_law,
                                  plot_utilization_heatmap)


# ---------------------------------------------------------------------------
# Hardware constants
# ---------------------------------------------------------------------------
# Calibrated for a single H100-80GB GPU serving a 7B fp16 model with
# continuous batching. These are per-slot figures (not whole-GPU).
#
# prefill_rate: H100 can prefill ~50k tok/s for 7B at full utilisation.
#   With batch_size=8 requests sharing the GPU → ~6,250 tok/s per slot.
#   We use 8,000 tok/s — conservative, achievable with good batching.
#   → mean input of 605 tokens takes ~75ms to prefill.
#
# decode_rate: H100 HBM 3.35 TB/s / 14 GB weights ≈ 239 tok/s peak.
#   With KV-cache optimisations (PagedAttention) → up to 500 tok/s.
#   → mean output of 102 tokens takes ~204ms to decode.
#   → E[S] ≈ 280ms per request per slot.
#   → At λ=7 req/s: ρ = 7 × 0.28 = 1.96 per slot.
#     Stable at bs≥4 (ρ_eff = 1.96/4 = 0.49). This ensures the campaign
#     sweep exhibits all three regimes across the batch size axis.

PREFILL_RATE = 8_000.0   # tokens/second per GPU slot during prefill
DECODE_RATE  =   500.0   # tokens/second per GPU slot during decode


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(
        description="LLM Serving Traffic Simulator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--trace",         default=None,
                   help="Azure LLM inference trace CSV (omit for synthetic).")
    p.add_argument("--trace-type",    default="conversation",
                   choices=["conversation", "coding"])
    p.add_argument("--slo-ms",        type=float, default=200.0,
                   help="P99 TTFT SLO target in milliseconds.")
    p.add_argument("--sim-duration",  type=float, default=600.0,
                   help="Simulated seconds per configuration.")
    p.add_argument("--output-dir",    default="output")
    p.add_argument("--no-plots",      action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    args = _parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    t_total = time.perf_counter()

    # ------------------------------------------------------------------
    # Step 1: Load trace
    # ------------------------------------------------------------------
    print("\n── Step 1: Load trace ──────────────────────────────────────")
    trace = load_trace(path=args.trace, trace_type=args.trace_type,
                       n_synthetic=50_000)
    print(f"  {len(trace):,} requests loaded")
    print(f"  input_tokens  : mean={trace['input_tokens'].mean():.0f}  "
          f"p99={np.percentile(trace['input_tokens'],  99):.0f}")
    print(f"  output_tokens : mean={trace['output_tokens'].mean():.0f}  "
          f"p99={np.percentile(trace['output_tokens'], 99):.0f}")

    # ------------------------------------------------------------------
    # Step 2: Fit distributions
    # ------------------------------------------------------------------
    print("\n── Step 2: Fit distributions ───────────────────────────────")

    inter_arrivals = np.diff(trace["timestamp_s"].values)
    inter_arrivals = inter_arrivals[inter_arrivals > 0]
    arrival_params = fit_exponential(inter_arrivals, label="inter-arrival (s)")

    input_len_params  = fit_lognormal(trace["input_tokens"].values,
                                      label="input token count")
    output_len_params = fit_lognormal(trace["output_tokens"].values,
                                      label="output token count")

    # Analytical service time moments from fitted token distributions and
    # hardware rates — used to compute the M/G/1 P-K theoretical prediction
    lam   = arrival_params.rate
    E_S   = (input_len_params.mean  / PREFILL_RATE +
             output_len_params.mean / DECODE_RATE)
    E_S2  = (input_len_params.second_moment  / PREFILL_RATE**2 +
             output_len_params.second_moment / DECODE_RATE**2 +
             2 * input_len_params.mean * output_len_params.mean
               / (PREFILL_RATE * DECODE_RATE))

    print(f"\n  Derived service time: E[S]={E_S*1000:.1f}ms  "
          f"E[S²]={E_S2:.6f}")

    rho = lam * E_S
    if rho < 1.0:
        Wq = lam * E_S2 / (2 * (1 - rho))
        W  = Wq + E_S
        print(f"  M/G/1 P-K (λ={lam:.2f}, 1 slot): "
              f"ρ={rho:.3f}  Wq={Wq*1000:.1f}ms  W={W*1000:.1f}ms")
    else:
        print(f"  ρ = {rho:.3f} ≥ 1 — single slot is unstable at λ={lam:.2f}")
        print(f"  Stable at batch_size ≥ {int(rho)+1} slots")

    # ------------------------------------------------------------------
    # Step 3: Distribution plots
    # ------------------------------------------------------------------
    if not args.no_plots:
        print("\n── Step 3: Distribution plots ──────────────────────────────")
        plot_token_distributions(trace["input_tokens"].values,
                                 trace["output_tokens"].values,
                                 output_dir=args.output_dir)
        plot_interarrival_distribution(trace["timestamp_s"].values,
                                       output_dir=args.output_dir)

    # ------------------------------------------------------------------
    # Step 4: Campaign sweep
    # ------------------------------------------------------------------
    print("\n── Step 4: Campaign sweep ──────────────────────────────────")
    campaign_df = run_campaign(
        input_len_params=input_len_params,
        output_len_params=output_len_params,
        prefill_rate=PREFILL_RATE,
        decode_rate=DECODE_RATE,
        mean_service_time=E_S,
        sim_duration=args.sim_duration,
        verbose=True,
    )
    csv_path = os.path.join(args.output_dir, "campaign_results.csv")
    campaign_df.to_csv(csv_path, index=False)
    print(f"  Results saved → {csv_path}")

    # ------------------------------------------------------------------
    # Step 5: Little's Law validation
    # ------------------------------------------------------------------
    print("\n── Step 5: Little's Law validation ────────────────────────")
    campaign_df = validate_littles_law(campaign_df, error_threshold=0.10)

    # ------------------------------------------------------------------
    # Step 6: K-means clustering
    # ------------------------------------------------------------------
    print("\n── Step 6: K-means clustering ──────────────────────────────")
    km_result = cluster_latency_profiles(campaign_df, k=3)
    campaign_df["cluster"] = km_result.labels
    campaign_df["regime"]  = [km_result.regime_names[l]
                               for l in km_result.labels]
    for regime, count in campaign_df["regime"].value_counts().items():
        print(f"  {regime:20s}: {count} configurations")

    inertia_curve = compute_inertia_curve(campaign_df, k_range=range(2, 8))

    # ------------------------------------------------------------------
    # Step 7: Knee-point detection
    # ------------------------------------------------------------------
    print("\n── Step 7: Knee-point detection ────────────────────────────")
    knee_points = find_knee_points(campaign_df, slo_ms=args.slo_ms)
    for bs, kp in sorted(knee_points.items()):
        print(f"  batch_size={bs:2d}: knee at {kp.throughput_rps:.1f} req/s  "
              f"P99={kp.p99_ttft_ms:.0f}ms  util={kp.utilization:.2f}")

    # ------------------------------------------------------------------
    # Step 8: Plots
    # ------------------------------------------------------------------
    if not args.no_plots:
        print("\n── Step 8: Plots ───────────────────────────────────────────")
        plot_throughput_latency(campaign_df, knee_points,
                                slo_ms=args.slo_ms,
                                output_dir=args.output_dir)
        plot_kmeans_clusters(campaign_df, km_result,
                             output_dir=args.output_dir)
        plot_elbow_curve(inertia_curve, output_dir=args.output_dir)
        plot_littles_law(campaign_df, output_dir=args.output_dir)
        plot_utilization_heatmap(campaign_df, output_dir=args.output_dir)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    elapsed = time.perf_counter() - t_total
    print(f"\n{'─'*60}")
    print(f"  Done in {elapsed:.1f}s")
    print(f"  Configurations simulated : {len(campaign_df)}")
    print(f"  Little's Law pass rate   : "
          f"{campaign_df['littles_ok'].mean()*100:.1f}%")
    print(f"  Outputs written to       : {args.output_dir}/")
    print(f"{'─'*60}")

    return campaign_df, km_result, knee_points


if __name__ == "__main__":
    main()
