"""
simulator.py
------------
Discrete-event simulation of an LLM serving system using SimPy.

Model
-----
                    ┌─────────────────────────────────────┐
  Poisson           │  GPU resource (capacity = batch_size) │
  arrivals ──►queue─┤                                       │
  rate λ            │  Per request:                         │
                    │    1. prefill_time = input_tok / prefill_rate  │
                    │    2. decode_time  = output_tok / decode_rate  │
                    └─────────────────────────────────────┘

Each request moves through four timed stages:
    ARRIVE → wait in queue → PREFILL → DECODE → COMPLETE

The token counts (input_tokens, output_tokens) are drawn independently
from log-normal distributions fitted to real trace data. Service times
are derived deterministically from token counts and hardware rates, with
a small log-normal jitter to capture GPU scheduling variance.

Recorded per request
--------------------
    queue_wait  : time spent waiting for a GPU slot (seconds)
    ttft        : time-to-first-token = queue_wait + prefill_time
    e2e         : end-to-end latency  = ttft + decode_time
    input_tokens, output_tokens
"""

import simpy
import numpy as np
from typing import NamedTuple

from distribution_fitter import LognormalParams


# ---------------------------------------------------------------------------
# Per-request record
# ---------------------------------------------------------------------------

class RequestRecord(NamedTuple):
    request_id:    int
    arrive_time:   float
    queue_wait:    float   # seconds waiting for a GPU slot
    prefill_time:  float   # seconds in prefill phase
    decode_time:   float   # seconds in decode phase
    ttft:          float   # queue_wait + prefill_time
    e2e:           float   # queue_wait + prefill_time + decode_time
    input_tokens:  int
    output_tokens: int


# ---------------------------------------------------------------------------
# SimConfig — all tunable knobs in one place
# ---------------------------------------------------------------------------

class SimConfig:
    """
    All parameters that define a single simulation run.

    arrival_rate      : λ in requests / second (Poisson process)
    batch_size        : concurrent GPU slots (simpy.Resource capacity)
    input_len_params  : fitted log-normal for input token count distribution
    output_len_params : fitted log-normal for output token count distribution
    prefill_rate      : GPU tokens/second during prefill (compute-bound phase)
    decode_rate       : GPU tokens/second during decode (memory-BW-bound phase)
    jitter_cv         : coefficient of variation for service time jitter
                        (models GPU scheduling noise, batching effects)
    sim_duration      : simulated wall-clock seconds
    warmup_duration   : requests arriving before this time are discarded
    rng_seed          : reproducibility
    """
    def __init__(self,
                 arrival_rate: float,
                 batch_size: int,
                 input_len_params: LognormalParams,
                 output_len_params: LognormalParams,
                 prefill_rate: float,
                 decode_rate: float,
                 jitter_cv: float = 0.15,
                 sim_duration: float = 600.0,
                 warmup_duration: float = 60.0,
                 rng_seed: int = 0):
        self.arrival_rate      = arrival_rate
        self.batch_size        = batch_size
        self.input_len_params  = input_len_params
        self.output_len_params = output_len_params
        self.prefill_rate      = prefill_rate
        self.decode_rate       = decode_rate
        self.jitter_cv         = jitter_cv
        self.sim_duration      = sim_duration
        self.warmup_duration   = warmup_duration
        self.rng_seed          = rng_seed


# ---------------------------------------------------------------------------
# Main simulator class
# ---------------------------------------------------------------------------

class LLMServingSimulator:
    """
    Runs one discrete-event simulation of an LLM serving endpoint.

    Usage
    -----
        cfg = SimConfig(...)
        sim = LLMServingSimulator(cfg)
        records = sim.run()
    """

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self._rng = np.random.default_rng(cfg.rng_seed)
        self._records: list[RequestRecord] = []

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> list[RequestRecord]:
        """Execute the simulation and return per-request records."""
        self._records = []
        env = simpy.Environment()
        gpu = simpy.Resource(env, capacity=self.cfg.batch_size)

        env.process(self._arrival_loop(env, gpu))
        env.run(until=self.cfg.sim_duration)

        # Discard warm-up period so statistics reflect steady state
        steady = [r for r in self._records
                  if r.arrive_time >= self.cfg.warmup_duration]
        return steady

    # ------------------------------------------------------------------
    # SimPy processes
    # ------------------------------------------------------------------

    def _arrival_loop(self, env: simpy.Environment,
                      gpu: simpy.Resource):
        """
        Generator process: produces requests at a Poisson rate.

        Inter-arrival times are exponentially distributed — the defining
        property of a Poisson process with rate λ. Each spawned request
        runs as an independent SimPy process sharing the same GPU resource.
        """
        req_id = 0
        while True:
            # Poisson inter-arrival: Exp(λ) → mean = 1/λ
            inter_arrival = self._rng.exponential(1.0 / self.cfg.arrival_rate)
            yield env.timeout(inter_arrival)

            # Spawn request process — does not block the arrival loop
            env.process(self._serve_request(env, gpu, req_id))
            req_id += 1

    def _serve_request(self, env: simpy.Environment,
                       gpu: simpy.Resource,
                       req_id: int):
        """
        Generator process: models the full lifecycle of one request.

        Stage 1 — queue:   yield gpu.request() blocks until a GPU slot is free.
        Stage 2 — prefill: GPU processes all input tokens in one parallel pass.
                           Duration = input_tokens / prefill_rate.
                           Compute-bound; dominated by large matrix multiplies.
        Stage 3 — decode:  GPU generates one token per forward pass.
                           Duration = output_tokens / decode_rate.
                           Memory-bandwidth-bound; must read KV cache each step.

        A small multiplicative jitter (log-normal, CV=jitter_cv) is applied to
        each phase to model GPU scheduling noise and batching variance. This is
        what makes the service time distribution General (M/G/1) rather than
        deterministic — and why E[S²] > E[S]², inflating P99 via the P-K formula.
        """
        arrive_time = env.now

        # Draw token counts from fitted distributions
        input_tokens  = max(1, int(self.cfg.input_len_params.sample(1, self._rng)[0]))
        output_tokens = max(1, int(self.cfg.output_len_params.sample(1, self._rng)[0]))

        # --- Stage 1: wait for a GPU slot -----------------------------------
        with gpu.request() as slot:
            yield slot
            queue_wait = env.now - arrive_time

            # --- Stage 2: prefill -------------------------------------------
            # Base prefill time is linear in input token count.
            # Jitter ~ LogNormal with CV=jitter_cv accounts for:
            #   - GPU kernel launch overhead
            #   - Variance in attention computation with different seq lengths
            #   - Batching effects when multiple requests share the GPU
            base_prefill = input_tokens / self.cfg.prefill_rate
            prefill_time = base_prefill * self._lognormal_jitter()
            yield env.timeout(prefill_time)
            ttft = env.now - arrive_time    # time-to-first-token

            # --- Stage 3: decode --------------------------------------------
            # Each of the output_tokens steps requires one forward pass that
            # reads the full KV cache from HBM → memory-bandwidth bottleneck.
            # Decode time is proportional to output length.
            base_decode = output_tokens / self.cfg.decode_rate
            decode_time = base_decode * self._lognormal_jitter()
            yield env.timeout(decode_time)

        # GPU slot released automatically when `with` block exits
        e2e = env.now - arrive_time

        self._records.append(RequestRecord(
            request_id=req_id,
            arrive_time=arrive_time,
            queue_wait=queue_wait,
            prefill_time=prefill_time,
            decode_time=decode_time,
            ttft=ttft,
            e2e=e2e,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        ))

    def _lognormal_jitter(self) -> float:
        """
        Draw a multiplicative jitter factor ~ LogNormal with mean=1, CV=jitter_cv.

        For a log-normal with mean=1:  mu = -sigma²/2
        For a target CV:               sigma² = log(1 + CV²)
        So the jitter factor has no bias (mean=1) but introduces variance
        that raises E[S²] above E[S]² — exactly the G in M/G/1.
        """
        cv = self.cfg.jitter_cv
        sigma2 = np.log(1.0 + cv ** 2)
        mu = -0.5 * sigma2
        return float(self._rng.lognormal(mean=mu, sigma=np.sqrt(sigma2)))
