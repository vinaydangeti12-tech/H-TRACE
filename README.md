# H-TRACE — Hybrid Neurosymbolic Architecture for Safe Autonomous Control in O-RAN

**Vinay Dangeti — Student ID 24279099**
MSc Artificial Intelligence, National College of Ireland — Practicum Part 2

**H-TRACE** (Hybrid Tiered Reasoning + Algorithmic Control for O-RAN) is a
neurosymbolic architecture for autonomous O-RAN / 5G network control. It keeps
generative AI **off** the real-time path, so a hallucination cannot reach the
control loop, and gives a **symbolic gate** — not a learned classifier — final
authority over every action.

| Tier | Timescale | Model class | Role |
|---|---|---|---|
| **Regional Coordinator** | non-real-time (~1 s) | Generative (Gemini) | Operator request → structured intent. **Never issues a command.** |
| **Edge control loop** | real-time (<100 ms) | Non-generative ML | Isolation Forest detects, LSTM forecasts, a fixed policy decides. |
| **Safety Gate** | real-time | Symbolic rules | Deterministic boundary checks before any action reaches equipment. |

### Implementation notes

Stated explicitly, since these determine the reported numbers:

- The LSTM forecaster is **PyTorch** (`torch.nn.LSTM`) — a small 48-unit,
  single-layer network. There is no TensorFlow/Keras anywhere in the project.
- One LSTM is trained **per series** (62 in total, one for each of the 14 real
  and 48 synthetic series), not one per KPI type.
- The Isolation Forest is unsupervised and is fit on the **whole series**, with
  `contamination=0.02`; it does not require a fault-free training split.
- Detection metrics are averaged over the labelled real series only; forecast
  metrics use the **median** across all 62 series (robust to the near-constant
  saturated cells whose tiny variance makes per-series R² explode).

---

## Repository layout

```
.
├── H_TRACE_Thesis.ipynb   Research pipeline — all 5 experiments, all report tables
├── app/                   Demonstrator application (see app/README.md)
│   ├── server/              Flask + SocketIO backend  (run app.py from HERE)
│   ├── client/              React + Vite dashboard
│   ├── agents/              Google ADK agent hierarchy
│   ├── requirements.txt     Demonstrator-only deps (subset of the root file)
│   └── start.bat            One-click launcher (Windows)
├── data/                  Network Operator KPIs dataset (Zenodo, bundled)
├── outputs/               Submitted results
│   ├── figures/             Report Figures 2-6
│   └── tables/              Report Tables 3-10
├── saved_models/          Cached LSTM weights (git-ignored, regenerated)
├── requirements.txt       Python dependencies for both deliverables
├── .env.example           Template — copy to .env and add your API key
└── README.md
```

---

## Dataset

**Network Operator KPIs Time Series Dataset** — Zenodo DOI
[`10.5281/zenodo.8147768`](https://doi.org/10.5281/zenodo.8147768), bundled in
`data/`. 14 real KPI series (with 15 labelled fault windows) + 48 synthetic
series, 5-minute sampling over ~37 days, values scaled to `[0, 1000]`.
KPI types: internet, sessions, vpn, downstream.

Scenario mapping:

- **Night Mode** — low-traffic regime of synthetic series (energy-saving intent)
- **Festival Mode** — high-traffic / peak regime (max-capacity intent)
- **Self-Healing** — labelled real fault windows (heal intent)

---

## 1. Research — `H_TRACE_Thesis.ipynb`

```bash
pip install -r requirements.txt
jupyter lab H_TRACE_Thesis.ipynb      # then: Kernel → Restart & Run All
```

Nothing else is required — no API key, no cloud account, fully offline. The
notebook contains the entire pipeline: the three-tier system, every baseline,
and all five experiments.

Expect roughly **17 minutes on the first run** (62 LSTMs are trained twice, once
per experiment that needs them). Weights are then cached to `saved_models/`, so
later runs take under a minute. Delete that folder to force a clean retrain.

### What it produces

| Report item | Output file | Experiment |
|---|---|---|
| Table 3 — detection | `outputs/tables/detection_comparison.csv` | 1 |
| Table 4 — forecasting | `outputs/tables/forecast_comparison.csv` | 1 |
| Table 6 — safety + latency | `outputs/tables/safety_comparison.csv` | 1 |
| Figures 2-6 | `outputs/figures/*.png` | 1 |
| Table 5 — volatility-gated | `outputs/tables/forecast_volatility_gated.csv` | 2 |
| Table 8 — fault-time ablation | `outputs/tables/gate_faulttime_ablation.csv` | 3 |
| Table 9 — Coordinator latency | `outputs/tables/latency_coordinator_vs_edge.csv` | 4 |
| Intent accuracy — Gemini vs keyword | `outputs/tables/gemini_intent_summary.csv`, `fig_gemini_intent_accuracy.png` | 5 |

`outputs/tables/latency_reproducibility_runs.csv` (report Table 10) is
hand-compiled from three independent timing runs — see *Reproducibility* below.

To write results somewhere else without touching the submitted ones:

```powershell
$env:HTRACE_RESULTS="C:\some\scratch\dir"     # tables + figures land there
```

---

## 2. Demonstrator application — `app/`

An interactive dashboard that replays the KPI dataset live and streams, per
region, the KPI series, Isolation-Forest detections, edge decisions and
Safety-Gate verdicts, with operator chat routed through the Gemini Coordinator.

Full instructions in **[app/README.md](app/README.md)**. Quick start on Windows:

```bat
app\start.bat
```

That single script checks the prerequisites, creates `.env`, installs the Python
and npm packages on first run, starts the backend, waits for it, then starts the
dashboard and opens it. Dashboard on <http://localhost:5173>, backend API on
<http://localhost:8000>. Close the two spawned console windows to stop.

### API key

Copy `.env.example` to `.env` at the **project root** and set
`GOOGLE_API_KEY=<your key>` (free at <https://aistudio.google.com/apikey>).

`.env` is git-ignored and must never be committed. **If no key is set the
application still runs** — the Coordinator falls back to a deterministic keyword
intent mapper, so the ML tiers and the Safety Gate behave exactly as reported.

---

## Evaluation metrics

- **Detection:** Precision, Recall, F1, ROC-AUC, PR-AUC (on labelled real faults)
- **Forecast:** MAE, RMSE, MAPE, sMAPE, R² (overall + per-KPI-type breakdown)
- **Safety:** False-Pass %, False-Block %, Control-loop Hallucination %
- **Operations:** mean / p95 decision latency (ms), % meeting the 100 ms Near-RT
  RIC budget
- **Self-healing:** fault recall over Self-Healing episodes
- **Certification:** Rule of Three 95% upper bound on the zero-defect claims

## Headline findings

1. **0 control-loop hallucinations** in 474 episodes (true rate < 0.64% at 95%
   confidence, Rule of Three) and **0/50 false-passes**.
2. The edge loop met the **100 ms Near-RT budget on 100% of episodes**, while the
   ~1 s generative step is kept off the control path by construction.
3. Detection **ROC-AUC 0.820**, on par with the best published detector class.
4. The **volatility-gated forecaster** beats both parent models
   (MAE 26.27, R² 0.761) — a negative result turned into a design rule.

---

## Baselines

| Baseline | What it is | Difference vs H-TRACE |
|---|---|---|
| **Tsourdinis et al. (ACM MobiCom 2024)** | ML (Isolation Forest) 5G anomaly detection — public code | no LSTM layer, no hierarchy, **no Safety Gate** |
| **OCSVM** | One-Class SVM anomaly detector | no forecasting / hierarchy / gate |
| **Threshold** | rolling z-score detector | classic pre-ML monitoring |
| **Persistence / Seasonal-Naive** | model-free forecasters | forecasting comparison for the LSTM |
| **H-TRACE NoGate** | ablation: H-TRACE with the Safety Gate disabled | isolates the gate's contribution |
| **Habib et al. HODT** | hierarchical decision transformer (literature only) | 11.5% false-pass; no public code |

---

## Reproducibility

Every metric except latency is computed from a fixed seed (`RANDOM_SEED = 42`)
and reproduces **exactly**. A clean re-run of `H_TRACE_Thesis.ipynb` reproduces
the committed `outputs/` bit-for-bit:

- `detection_comparison.csv`, `forecast_comparison.csv`, `per_scenario.csv`,
  `forecast_volatility_gated.csv`, `forecast_volatility_gated_per_series.csv`
  (all 62 series, full float precision) and `gate_faulttime_ablation.csv` —
  **identical**.
- `fig_detection_comparison.png`, `fig_forecast_comparison.png`,
  `fig_forecast_by_kpi.png`, `fig_safety_ablation.png` — **byte-for-byte
  identical**.
- `master_comparison.csv` and `safety_comparison.csv` — identical in every
  column except the two latency columns.

**Latency is the one exception, by nature.** It is a wall-clock measurement on a
physical CPU, not a quantity derived from the seed, so it varies with background
load, power mode and thermal state. The edge loop was timed three independent
times:

| Run | Edge mean (ms) | Edge p95 (ms) | Episodes within 100 ms budget |
|---|---|---|---|
| 1 (initial) | 28.75 | 34.30 | 100% (474/474) |
| 2 (submitted results) | 43.03 | 56.12 | 100% (474/474) |
| 3 (independent re-run) | 61.11 | 77.29 | 100% (474/474) |

The headline is run-independent: **every run met the 100 ms Near-RT RIC budget on
100% of episodes**. The gate-on vs gate-off difference within any single run is
smaller than the variation between runs, so the Safety Gate adds no measurable
overhead. Data: `outputs/tables/latency_reproducibility_runs.csv` (report
Table 10).

`fig_latency.png` plots those wall-clock bars and therefore also varies between
runs, while remaining visually equivalent — all systems far below the 100 ms line.

> The Gemini row of `latency_coordinator_vs_edge.csv` and the Gemini column of
> the intent-accuracy experiment are produced **only when an API key is set**.
> Without one the notebook reports the offline keyword baseline alone and skips
> the comparison; no other result depends on it.

With a key configured, Experiment 5 reproduces the Coordinator claim: **Gemini
100% intent accuracy vs 62.5% for the keyword baseline**. The gap is entirely on
indirect phrasing — both score 100% on keyword-friendly commands, while on the
nine hard commands the keyword mapper drops to 40%, defaulting to `heal` on
inputs like *"the stadium is sold out tonight"* and *"nobody's around, let's cut
the electricity bill on those towers"*. Gemini classifies all nine correctly.
This affects only the human-facing intent layer — the Safety Gate's 0%
false-pass guarantee is deterministic and independent of the intent classifier.
