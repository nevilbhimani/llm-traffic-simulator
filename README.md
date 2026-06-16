# LLM Serving Traffic Simulator

Discrete-event simulation of an LLM serving system using SimPy and M/G/1
queueing theory. Models request arrivals as a Poisson process, service
time as a log-normal distribution fitted to real vLLM traces, and sweeps
75+ parameter configurations to characterise throughput–latency tradeoffs.

## Project structure

```
llm_traffic_simulator/
├── trace_loader.py         Ingest Azure trace CSV or generate synthetic data
├── distribution_fitter.py  Fit log-normal / exponential to trace data
├── simulator.py            SimPy discrete-event simulation engine
├── campaign.py             Parameter sweep over (arrival_rate, batch_size)
├── analysis.py             K-means, knee-point detection, Little's Law
├── visualizer.py           All diagnostic plots
└── main.py                 End-to-end pipeline
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
# Synthetic workload (no data needed)
python main.py

# Real Azure trace (download from github.com/Azure/AzurePublicDataset)
python main.py --trace AzureLLMInferenceTrace_conv.csv

# Coding workload, 350ms SLO
python main.py --trace AzureLLMInferenceTrace_code.csv \
               --trace-type coding --slo-ms 350
```

## What gets produced

| File | Description |
|---|---|
| `output/01_token_distributions.png` | Input/output token histograms with log-normal fits |
| `output/02_interarrival_distribution.png` | Inter-arrival distribution + Poisson CV check |
| `output/03_throughput_latency.png` | P99/P50 curves per batch size with knee-points |
| `output/04_kmeans_clusters.png` | Behavioural regime scatter (underloaded/sat/collapsed) |
| `output/05_elbow_curve.png` | K-means elbow for cluster count selection |
| `output/06_littles_law.png` | L vs λW scatter — simulator correctness check |
| `output/07_utilization_heatmap.png` | GPU utilisation across the full config grid |
| `output/campaign_results.csv` | All per-configuration statistics |

## Theoretical background

- **M/G/1 queue**: arrivals are Poisson (M), service times are log-normal
  (General), single GPU slot per batch element. The Pollaczek-Khinchine
  mean formula `Wq = λE[S²] / 2(1-ρ)` predicts waiting time analytically.
- **Little's Law**: `L = λW` is used to validate simulator correctness.
  Measured mean in-flight requests must match `arrival_rate × mean_latency`
  within 10%.
- **Knee-point**: found as the last operating point where P99 TTFT remains
  below the SLO. Beyond this point small increases in load cause
  super-linear latency growth.

## Hardware constants (main.py)

```python
PREFILL_RATE_TOKENS_PER_SEC = 15_000   # calibrate to your GPU + model
DECODE_RATE_TOKENS_PER_SEC  =    140   # A100-80GB, 7B fp16 model
```
