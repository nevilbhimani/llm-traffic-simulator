"""
trace_loader.py
---------------
Ingests the Azure LLM Inference Dataset (2023/2024) and returns a
clean, typed dataframe ready for distribution fitting.

Azure trace schema (both 2023 and 2024 releases):
    TIMESTAMP       — invocation datetime (ISO format)
    ContextTokens   — number of input (prompt) tokens
    GeneratedTokens — number of output tokens

If no real trace file is available on disk we synthesise a realistic
stand-in that preserves the statistical properties documented in the
Splitwise (ISCA 2024) and DynamoLLM (HPCA 2025) papers:

    * Input lengths:  log-normal, heavy right tail (coding trace is
                      more skewed than the conversation trace)
    * Output lengths: log-normal, mean ≈ 60–120 tokens, σ ≈ 1.2–1.6
                      in log space
    * Arrivals:       Poisson at ≈ 7 req/s for the conversation trace

These numbers come directly from Figure 2 and Table 1 of the
Splitwise paper and Figure 3 of DynamoLLM.
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants — derived from published trace analyses
# ---------------------------------------------------------------------------

# Log-normal parameters for the *conversation* service trace
# (closer to a general chat workload; easier to reason about)
_CONV_INPUT_LOGNORM  = dict(mu=5.8,  sigma=1.10)   # mean ≈ 500 tokens
_CONV_OUTPUT_LOGNORM = dict(mu=3.9,  sigma=1.20)   # mean ≈ 65 tokens

# Coding trace is longer on both ends
_CODE_INPUT_LOGNORM  = dict(mu=6.4,  sigma=1.30)
_CODE_OUTPUT_LOGNORM = dict(mu=4.6,  sigma=1.55)

# Approximate peak arrival rate seen in the published traces (req / second)
_CONV_ARRIVAL_RATE = 7.0
_CODE_ARRIVAL_RATE = 3.5


def load_trace(path: str | None = None,
               trace_type: str = "conversation",
               n_synthetic: int = 50_000,
               rng_seed: int = 42) -> pd.DataFrame:
    """
    Load an Azure LLM inference trace CSV, or synthesise one if the
    file is not present.

    Parameters
    ----------
    path        : Path to a real Azure CSV file. ``None`` → synthesise.
    trace_type  : ``"conversation"`` or ``"coding"``.  Used only when
                  synthesising; ignored when loading a real file.
    n_synthetic : Number of synthetic requests to generate.
    rng_seed    : Reproducibility seed for the synthetic generator.

    Returns
    -------
    pd.DataFrame with columns:
        timestamp_s     — arrival time in seconds from trace start (float)
        input_tokens    — ContextTokens (int)
        output_tokens   — GeneratedTokens (int)
    """
    if path is not None and Path(path).exists():
        df = _load_real(path)
    else:
        if path is not None:
            warnings.warn(
                f"Trace file '{path}' not found — using synthetic data.",
                stacklevel=2,
            )
        df = _synthesise(trace_type, n_synthetic, rng_seed)

    _validate(df)
    return df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_real(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path, parse_dates=["TIMESTAMP"])
    raw = raw.sort_values("TIMESTAMP").reset_index(drop=True)

    # Convert absolute timestamps → elapsed seconds from first request
    t0 = raw["TIMESTAMP"].iloc[0]
    elapsed = (raw["TIMESTAMP"] - t0).dt.total_seconds()

    return pd.DataFrame({
        "timestamp_s":  elapsed.values.astype(float),
        "input_tokens": raw["ContextTokens"].values.astype(int),
        "output_tokens": raw["GeneratedTokens"].values.astype(int),
    })


def _synthesise(trace_type: str, n: int, seed: int) -> pd.DataFrame:
    """
    Generate synthetic trace data that mirrors the statistical shape of
    the published Azure traces without copying any real values.
    """
    rng = np.random.default_rng(seed)

    if trace_type == "coding":
        ip = _CODE_INPUT_LOGNORM
        op = _CODE_OUTPUT_LOGNORM
        arrival_rate = _CODE_ARRIVAL_RATE
    else:
        ip = _CONV_INPUT_LOGNORM
        op = _CONV_OUTPUT_LOGNORM
        arrival_rate = _CONV_ARRIVAL_RATE

    # Arrivals: Poisson process → exponential inter-arrivals
    inter_arrivals = rng.exponential(1.0 / arrival_rate, size=n)
    timestamps = np.cumsum(inter_arrivals)

    # Token counts: log-normal, clipped to plausible range
    input_tokens = rng.lognormal(mean=ip["mu"], sigma=ip["sigma"], size=n)
    input_tokens = np.clip(input_tokens, 1, 32_768).astype(int)

    output_tokens = rng.lognormal(mean=op["mu"], sigma=op["sigma"], size=n)
    output_tokens = np.clip(output_tokens, 1, 4_096).astype(int)

    return pd.DataFrame({
        "timestamp_s":  timestamps,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    })


def _validate(df: pd.DataFrame) -> None:
    required = {"timestamp_s", "input_tokens", "output_tokens"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Trace dataframe is missing columns: {missing}")

    assert (df["input_tokens"]  > 0).all(), "input_tokens must be positive"
    assert (df["output_tokens"] > 0).all(), "output_tokens must be positive"
    assert df["timestamp_s"].is_monotonic_increasing, \
        "timestamps must be sorted ascending"
