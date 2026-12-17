# DriftGuard

Streaming observatory for ML concept drift and silent model failure. Prediction events go in over HTTP,
get buffered in Redis Streams, and an async worker compares a sliding-window sample of live traffic against
a frozen reference using statistical tests implemented from scratch on NumPy. Alerts, time series and
root-cause slices (the feature regions where drift or degradation is concentrated) are stored in
SQLite or PostgreSQL, exported to Prometheus and shown on a small dashboard.

```mermaid
flowchart LR
    C[Serving clients] -->|POST /v1/events| API[FastAPI ingest]
    API -->|XADD, backpressure 429| R[(Redis Streams)]
    R -->|XREADGROUP / XACK| W[Async drift worker]
    W --> M[DriftMonitor per model]
    M --> S[Slice finder]
    M -->|metrics, alerts| DB[(SQLite / PostgreSQL)]
    S -->|slice reports| DB
    W -->|:9100/metrics| P[Prometheus]
    API -->|/metrics| P
    DB --> API
    API --> D[Dashboard at /]
    R -.->|malformed entries| DL[(dead-letter stream)]
```

## What is implemented from scratch

| Component | Module | Notes |
|---|---|---|
| Two-sample KS | `stats/ks.py` | exact statistic, asymptotic Kolmogorov p-value; checked against SciPy |
| PSI, Jensen-Shannon | `stats/psi.py`, `stats/divergence.py` | reference-quantile bins; JS in bits, bounded to [0, 1] |
| Sliding-window reservoir | `stats/reservoir.py` | uniform k-sample of the last W rows via priorities and dominance counts; O(k log(W/k)) state |
| ADWIN | `stats/adwin.py` | exponential-histogram buckets, variance-aware cut bound |
| Page-Hinkley | `stats/page_hinkley.py` | two-sided, thresholds in units of the running standard deviation |
| Embedding MMD | `stats/mmd.py` | RBF kernel, median bandwidth, unbiased estimator, vectorised permutation test |
| Slice discovery | `slices.py` | weighted-Gini decision tree on quantile bins; leaves ranked by a binomial z-score |
| Drift injector | `injector.py` | covariate (global or localised to a slice), prior (rejection sampling) and concept drift |

## How a model is monitored

The first 2,000 events of a model freeze its reference. Every 250 events afterwards a 400-row reservoir sample
of the last 1,000 events is tested per input feature and for the prediction score: KS, PSI and JS. A feature alert
requires KS (Bonferroni-corrected, alpha 0.001) **and** PSI >= 0.2. If embeddings are sent, MMD runs on them and must
be significant in two consecutive checks. ADWIN and Page-Hinkley run per event on prediction confidence and,
when labels have arrived, on the error indicator. Alerts are edge-triggered. Each incident schedules one
root-cause analysis 500 events later: a drift slice report (reference vs. window), and an error or
low-confidence slice report where the failure indicator is concentrated.

Events carry `prediction` (probability of the positive class), optional `label` (0/1, may arrive on any event),
optional `embedding`:

```bash
curl -X POST localhost:8000/v1/events -H 'content-type: application/json' -d '{
  "model_id": "fraud-v3",
  "events": [{"features": {"amount": 41.2, "age_days": 12}, "prediction": 0.83, "label": 1,
              "embedding": [0.1, -0.4, 0.2]}]
}'
```

## Quickstart

```bash
docker compose up --build            # redis, api (:8000), worker (:9100), prometheus (:9090)
pip install -e .                     # or: pip install -e ".[dev,postgres]"
driftguard-replay --events 20000 --drift-at 8000 --kind covariate --slice-feature 2
open http://localhost:8000           # dashboard; GET /v1/models/demo/alerts for the raw alerts
```

Without Docker: run `redis-server`, then `driftguard-api` and `driftguard-worker` in two shells.
Use `docker compose --profile postgres up` with `DRIFTGUARD_DB_URL=postgresql://driftguard:driftguard@postgres/driftguard`
for PostgreSQL. All thresholds are environment variables: `DRIFTGUARD_REDIS_URL`, `DRIFTGUARD_DB_URL`,
`DRIFTGUARD_MAX_BACKLOG`, and every `MonitorConfig` field as `DRIFTGUARD_<FIELD>` (for example `DRIFTGUARD_PSI_THRESHOLD`).

## Benchmarks

Reproduce with `python -m benchmarks.bench_detection` and `python -m benchmarks.bench_throughput`;
raw output is in `benchmarks/results/`. Detection: 20 independent synthetic streams per cell (own model weights and data),
drift injected at event 4000, delay counted in events after onset (checks run every 250 events, so delays
are multiples of that for window tests), detections later than 3000 events count as misses. False alarms
come from 20 drift-free streams of 16,000 events each.

### Detection, default settings (detected runs @ median samples-to-detect)

| scenario | KS+PSI gate | MMD | ADWIN (error) | Page-Hinkley (error) | ADWIN (confidence) | Page-Hinkley (confidence) |
|---|---|---|---|---|---|---|
| covariate sigma=0.5 | 20/20 @ 1000 | 16/20 @ 1375 | 0/20 | 0/20 | 0/20 | 0/20 |
| covariate sigma=1.0 | 20/20 @ 500 | 20/20 @ 750 | 0/20 | 0/20 | 2/20 @ 656 | 0/20 |
| covariate sigma=2.0 | 20/20 @ 250 | 20/20 @ 625 | 7/20 @ 1952 | 0/20 | 9/20 @ 448 | 0/20 |
| local covariate sigma=2.5 (x2>0.5) | 20/20 @ 750 | 19/20 @ 1000 | 3/20 @ 2368 | 0/20 | 7/20 @ 928 | 1/20 @ 574 |
| prior pi=0.6 | 0/20 | 1/20 @ 1500 | 0/20 | 0/20 | 0/20 | 0/20 |
| prior pi=0.8 | 20/20 @ 1000 | 17/20 @ 1250 | 0/20 | 0/20 | 0/20 | 0/20 |
| concept m=0.5 | 0/20 | 0/20 | 20/20 @ 224 | 20/20 @ 279 | 0/20 | 0/20 |
| concept m=1.0 | 0/20 | 0/20 | 20/20 @ 64 | 20/20 @ 117 | 0/20 | 0/20 |
| concept m=1.0, 10% labels | 0/20 | 0/20 | 20/20 @ 982 | 20/20 @ 1496 | 0/20 | 0/20 |
| **false alarms / 10k events (null runs with any)** | 0.00 (0/20) | 0.00 (0/20) | 0.00 (0/20) | 0.00 (0/20) | 0.00 (0/20) | 0.00 (0/20) |

How to read it: covariate and prior drift show up in the input and score tests, not in confidence or error;
concept drift leaves every input and score test silent and is caught only through labels. The combined policy
raised 0 alarms on 20 null streams. A prior shift to pi=0.6 is too small to see at these window sizes.

### Samples-to-detect vs. false-alarm rate (threshold sweeps)

| KS alpha (Bonferroni over 7 columns) | false alarms /10k | null runs with alarm | covariate sigma=1.0 | prior pi=0.8 |
|---|---|---|---|---|
| 0.05 | 1.36 | 17/20 | 20/20 @ 250 | 20/20 @ 500 |
| 0.01 | 0.18 | 5/20 | 20/20 @ 250 | 20/20 @ 500 |
| 0.001 | 0.00 | 0/20 | 20/20 @ 500 | 20/20 @ 750 |
| 0.0001 | 0.00 | 0/20 | 20/20 @ 500 | 20/20 @ 750 |
| 1e-06 | 0.00 | 0/20 | 20/20 @ 500 | 20/20 @ 750 |
| 1e-09 | 0.00 | 0/20 | 20/20 @ 500 | 20/20 @ 1000 |

| PSI threshold | false alarms /10k | null runs with alarm | covariate sigma=1.0 | prior pi=0.8 |
|---|---|---|---|---|
| 0.05 | 6.21 | 20/20 | 20/20 @ 250 | 20/20 @ 375 |
| 0.1 | 0.00 | 0/20 | 20/20 @ 500 | 20/20 @ 750 |
| 0.2 | 0.00 | 0/20 | 20/20 @ 500 | 20/20 @ 1000 |
| 0.25 | 0.00 | 0/20 | 20/20 @ 750 | 15/20 @ 1000 |
| 0.4 | 0.00 | 0/20 | 20/20 @ 750 | 2/20 @ 2125 |

| ADWIN delta | false alarms /10k | null runs with alarm | concept m=0.5 | concept m=1.0, 10% labels |
|---|---|---|---|---|
| 0.1 | 0.19 | 4/20 | 20/20 @ 96 | 20/20 @ 446 |
| 0.01 | 0.00 | 0/20 | 20/20 @ 160 | 20/20 @ 726 |
| 0.002 | 0.00 | 0/20 | 20/20 @ 224 | 20/20 @ 982 |
| 0.0001 | 0.00 | 0/20 | 20/20 @ 288 | 20/20 @ 1301 |

| Page-Hinkley threshold (sigma units) | false alarms /10k | null runs with alarm | concept m=0.5 | concept m=1.0, 10% labels |
|---|---|---|---|---|
| 10.0 | 50.09 | 20/20 | 20/20 @ 27 | 20/20 @ 126 |
| 20.0 | 10.09 | 20/20 | 20/20 @ 32 | 20/20 @ 144 |
| 40.0 | 0.97 | 19/20 | 20/20 @ 81 | 20/20 @ 420 |
| 60.0 | 0.19 | 6/20 | 20/20 @ 160 | 20/20 @ 762 |
| 100.0 | 0.00 | 0/20 | 20/20 @ 279 | 20/20 @ 1496 |

Sweeps for JS, MMD and the confidence detectors are in `benchmarks/results/detection.md`. The shipped defaults
(KS alpha 0.001, PSI 0.2, ADWIN delta 0.002, Page-Hinkley 100) sit at the knee where the null false-alarm rate reaches zero
on this benchmark.

### Throughput

| stage | events/sec |
|---|---|
| Monitor only (6 features + score, labels) | 41,475 |
| Monitor only, plus 16-d embedding MMD | 25,154 |
| Redis Streams to worker to SQLite (drain of 100k queued events) | 21,826 |
| HTTP ingest to Redis (250-event requests, 8 concurrent clients) | 18,803 |

Measured on 1 vCPU (Linux-6.18.44-fc-v2771-x86_64-with-glibc2.39), Python 3.12.3, Redis 7.0.15.
The load generator, API, Redis and worker all share that one CPU, so the HTTP figure is a floor for a real deployment.

## Development

```bash
pip install -e ".[dev,postgres]"
pytest -q                                   # fakeredis + SQLite by default
REDIS_URL=redis://localhost:6379/0 DRIFTGUARD_TEST_POSTGRES_URL=postgresql://... pytest -q   # real Redis and Postgres
ruff check . && ruff format --check .
```

The suite covers statistics against SciPy references, detector false-alarm and delay behaviour, slice recovery of planted
regions, API validation and backpressure, and the full ingest to worker to store path including restart recovery,
schema mismatches and dead-lettering.

## Limitations

- Binary classifiers only: `prediction` is P(positive). Regression and multiclass models are not supported.
- The reference is the first 2,000 events of each model and never refreshes; there is no re-baseline endpoint yet.
  Monitor state lives in worker memory, so a worker restart rebuilds the reference from new traffic (queued, unacknowledged entries are replayed).
- One worker consumer per stream. Scaling out needs the models sharded across streams, which is not implemented.
- Detection granularity is the check interval (250 events), and each reservoir sample is 400 rows, so very small shifts need
  many events (see the tables). Confidence-based detectors are weak proxies: they miss prior drift entirely.
  Concept drift needs labels; with 10% labels the delay is roughly ten times longer.
- Slice discovery finds axis-aligned regions with a depth-3 tree on input features. The leaf where the shifted mass sits
  ranks first; the conditioning feature of a localised shift can appear only in a lower-ranked leaf (see `tests/test_pipeline.py`).
  Drift along rotated (non-axis-aligned) directions and embedding-space drift are not sliced.
- False-alarm numbers come from stationary Gaussian synthetic data. Real traffic with heavy tails, seasonality or autocorrelation will alarm more;
  tune thresholds on your own history. Repeated checks are not corrected for beyond the confirmation rule on MMD.
- Throughput numbers are from a single shared vCPU with synthetic payloads. PostgreSQL is covered by tests but not benchmarked.
- No authentication on the API, no retention policy on the metrics tables (about 25 rows per check).
- The `Dockerfile` and Compose stack were written and YAML-validated but not built in the development sandbox (no Docker daemon); the CI `docker` job builds the image.
