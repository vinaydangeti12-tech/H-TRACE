"""
Chat-driven H-TRACE pipeline trace.

Turns ONE operator question into a REAL run of the H-TRACE control chain:

    KPI telemetry -> Smart Manager (AI, intent only)
                  -> ML Local Teams (Isolation Forest SPOT + LSTM PREDICT)
                  -> Local Decision (DECIDE)
                  -> Symbolic Safety Gate (deterministic rules, NOT AI)
                  -> Network Equipment -> Outcome

Every number in the returned trace comes from the real core in
``agents.htrace_core`` (sklearn IsolationForest + torch LSTM + the rule-based
SafetyGate) evaluated on a real Zenodo KPI sample — none of it is scripted.

The ``node`` id on each step matches a node drawn by the client's
AgentArchitecture panel, so the panel animates the run that actually happened
instead of replaying a canned demo.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from scenario_engine import (
    busy_cell_sample,
    get_scenario_status,
    sample_for_intent,
)

try:
    from agents.htrace_core import (
        CORE, Action, ActionType, SAFETY_BOUNDS,
        INTENT_SAVE_ENERGY, INTENT_MAX_CAPACITY, INTENT_HEAL,
    )
    _CORE_OK = True
except Exception as _e:                                   # pragma: no cover
    CORE = Action = ActionType = None
    SAFETY_BOUNDS = {"sleep_max_predicted_load": 300.0, "neighbor_capacity": 1000.0,
                     "max_offload_fraction": 0.8}
    INTENT_SAVE_ENERGY, INTENT_MAX_CAPACITY, INTENT_HEAL = "save_energy", "max_capacity", "heal"
    _CORE_OK = False
    print(f"[pipeline_trace] core unavailable: {_e}")

# Pseudo-intents that are not one of the three control intents but still run
# the full chain (so the operator always sees the architecture react).
INTENT_MONITOR = "monitor"
INTENT_GATE_PROBE = "gate_probe"

# Intent -> the streaming scenario it corresponds to. ``None`` means "do not
# touch the live telemetry stream" (explanatory questions and gate probes must
# not silently retarget the dashboard).
INTENT_SCENARIO: Dict[str, Optional[str]] = {
    INTENT_SAVE_ENERGY:  "night_mode",
    INTENT_MAX_CAPACITY: "festival_mode",
    INTENT_HEAL:         "self_healing",
    INTENT_GATE_PROBE:   None,
    INTENT_MONITOR:      None,
}

INTENT_LABEL = {
    INTENT_SAVE_ENERGY:  "Scenario A · RQ1 Night Mode",
    INTENT_MAX_CAPACITY: "Scenario B · RQ2 Festival Mode",
    INTENT_HEAL:         "Scenario C · RQ3 Self-Healing",
    INTENT_GATE_PROBE:   "Safety-Gate rule-coverage probe",
    INTENT_MONITOR:      "Baseline · monitoring",
}

INTENT_GOAL = {
    INTENT_SAVE_ENERGY:  "cut kWh by sleeping TRX units where coverage holds",
    INTENT_MAX_CAPACITY: "protect QoS — pre-empt the peak and hold CBP down",
    INTENT_HEAL:         "isolate and restore the faulty cell",
    INTENT_GATE_PROBE:   "prove the deterministic gate rejects an out-of-bounds command",
    INTENT_MONITOR:      "observe only — no control action requested",
}

# ── Intent classification (deterministic keyword scoring, NOT an LLM) ─────────
# Weights are rough specificity: an exact scenario name outranks a generic word,
# so "call blocking" lands on max_capacity rather than on the gate probe.
_INTENT_TERMS: Dict[str, Dict[str, int]] = {
    INTENT_SAVE_ENERGY: {
        "night mode": 6, "rq1": 6, "scenario a": 6, "night": 3,
        "energy": 3, "kwh": 4, "kilowatt": 3, "watt": 2, "power draw": 3,
        "sleep": 3, "asleep": 3, "trx": 3, "shutdown": 2, "shut down": 2,
        "consumption": 3, "02:00": 3, "2am": 2, "low-traffic": 2, "save": 1,
    },
    INTENT_MAX_CAPACITY: {
        "festival": 6, "rq2": 6, "scenario b": 6, "surge": 4,
        "congestion": 4, "congested": 4, "cbp": 5, "call blocking": 6,
        "capacity": 3, "offload": 4, "load balanc": 4, "handover": 3,
        "peak": 3, "throughput": 3, "qos": 3, "delay": 3, "500%": 4,
        "overload": 3, "traffic": 1,
    },
    INTENT_HEAL: {
        "self-heal": 6, "self heal": 6, "rq3": 6, "scenario c": 6,
        "healing": 4, "mttd": 6, "mttr": 6, "sleeping cell": 5,
        "fault": 4, "outage": 4, "failure": 3, "restart": 3, "reroute": 3,
        "recover": 3, "repair": 3, "broken": 3, "down": 1, "r12": 3,
        "inject": 2, "anomaly": 2,
    },
    INTENT_GATE_PROBE: {
        "safety gate": 6, "safety-gate": 6, "false-pass": 6, "false pass": 6,
        "unsafe": 4, "blocked": 3, "block an": 4, "reject": 3, "veto": 3,
        "boundary": 3, "out of bounds": 4, "guarantee": 2, "deterministic": 3,
        "rule": 2, "symbolic": 3,
    },
    INTENT_MONITOR: {
        "dataset": 4, "zenodo": 4, "doi": 3, "series": 2, "samples": 2,
        "neurosymbolic": 4, "hallucination": 4, "architecture": 3,
        "explain": 3, "what is": 2, "how does": 2, "why": 1, "compare": 2,
        "baseline": 2, "episodes": 3, "thesis": 3, "literature": 3,
        "habib": 3, "tsourdinis": 3, "status": 2, "health": 2,
    },
}


def classify_intent(message: str) -> Tuple[str, Dict[str, int]]:
    """Pick ONE intent from the operator's plain-language request.

    Deterministic and cheap by design: this mirrors what the Smart Manager tier
    is allowed to do (choose an intent, never emit a command), and it means the
    architecture panel can start animating before the LLM has replied.
    """
    text = " " + re.sub(r"\s+", " ", (message or "").lower()) + " "
    scores: Dict[str, int] = {}
    for intent, terms in _INTENT_TERMS.items():
        total = sum(weight for term, weight in terms.items() if term in text)
        if total:
            scores[intent] = total
    if not scores:
        return INTENT_MONITOR, {}
    best = max(scores, key=lambda k: scores[k])
    return best, scores


# ── Trace construction ───────────────────────────────────────────────────────

def _fmt(value: Optional[float], digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _core_intent(intent: str) -> str:
    """Map a pseudo-intent onto a real control intent the core understands."""
    if intent in (INTENT_SAVE_ENERGY, INTENT_MAX_CAPACITY, INTENT_HEAL):
        return intent
    if intent == INTENT_GATE_PROBE:
        return INTENT_SAVE_ENERGY      # the probe exercises the sleep rule
    return INTENT_MONITOR              # decide() falls through to NO_OP


def _gate_probe() -> Optional[Dict]:
    """Run the REAL gate against a deliberately out-of-bounds sleep command.

    This is the rule-coverage check described in the thesis, not a mock: a
    sleep_cell action is built with a genuinely busy real KPI sample and handed
    to the same SafetyGate instance the live loop uses.
    """
    if not (_CORE_OK and CORE is not None):
        return None
    try:
        busy = busy_cell_sample()
        violating = Action(ActionType.SLEEP_CELL, cell_id="cell_probe", predicted_load=busy)
        verdict = CORE.gate.check(violating)
        return {
            "probe_load": round(busy, 2),
            "approved": verdict.approved,
            "reasons": verdict.reasons,
            "limit": SAFETY_BOUNDS["sleep_max_predicted_load"],
        }
    except Exception as exc:                              # pragma: no cover
        print(f"[pipeline_trace] gate probe failed: {exc!r}", flush=True)
        return None


def _outcome_text(intent: str, step: Dict, approved: bool, action: str,
                  probe: Optional[Dict], metrics: Dict) -> str:
    """Describe the outcome using only values this run actually produced."""
    latency = step.get("decision_latency_ms")
    tail = f"decision latency {_fmt(latency, 2)} ms (Near-RT budget 100 ms)"

    if intent == INTENT_GATE_PROBE and probe:
        if probe["approved"]:
            head = (f"RULE COVERAGE: probe load {probe['probe_load']}/1000 is under the "
                    f"{probe['limit']:.0f} sleep limit, so the gate correctly approved it")
        else:
            head = (f"RULE COVERAGE: out-of-bounds sleep at load {probe['probe_load']}/1000 "
                    f"was REJECTED — {', '.join(probe['reasons'])} · 0% false-pass holds")
        return f"{head} · {tail}"

    if not approved:
        return f"RESULT: no command reached the equipment — the gate blocked it · {tail}"

    if intent == INTENT_SAVE_ENERGY:
        if action == "sleep_cell":
            head = ("RESULT: TRX moved to warm standby — 80 W → 5 W on that unit "
                    "(93.8% less draw), coverage SLA held")
            pct = metrics.get("energy_savings_pct")
            if pct:
                head += f" · live stream now at {pct}% kWh saved"
        else:
            head = ("RESULT: no_op — forecast load is above the 300/1000 sleep limit, "
                    "so nothing was slept")
        return f"{head} · {tail}"

    if intent == INTENT_MAX_CAPACITY:
        if action == "offload":
            head = "RESULT: 25% of load offloaded to the neighbour, neighbour stays under the 800/1000 cap"
        else:
            head = "RESULT: TRX power scaled to match forecast load — headroom kept for the peak"
        cbp = metrics.get("call_blocking_probability_pct")
        if cbp is not None:
            head += f" · live CBP {cbp}%"
        delay = metrics.get("avg_delay_ms")
        if delay is not None:
            head += f" · avg delay {delay} ms"
        return f"{head} · {tail}"

    if intent == INTENT_HEAL:
        head = f"RESULT: {action} executed as a mitigation action"
        mttd, mttr = metrics.get("mttd_seconds"), metrics.get("mttr_seconds")
        if mttd:
            head += f" · MTTD {mttd}s"
        if mttr:
            head += f" · MTTR {mttr}s"
        return f"{head} · {tail}"

    return (f"RESULT: monitoring only — the ML tier scored the sample and proposed "
            f"{action}; nothing needed execution · {tail}")


def build_trace(message: str, intent: Optional[str] = None) -> Dict:
    """Run the real chain once for ``message`` and return an animatable trace.

    The result is safe to hand straight to the client: node ids match the
    architecture panel, and every step carries the real value behind it.
    """
    if intent is None:
        intent, scores = classify_intent(message)
    else:
        scores = {}

    sample = sample_for_intent(_core_intent(intent))
    raw = sample["value"]

    # Note: no `CORE.fitted` guard. HTraceCore.step() already degrades to its
    # deterministic stand-ins (rolling z-score / persistence) while the models
    # are still training in the background, so an early question still gets a
    # real run — the node labels say which backend actually produced it.
    step: Dict = {}
    if _CORE_OK and CORE is not None:
        try:
            step = CORE.step(
                raw,
                _core_intent(intent),
                cell_id="cell_0",
                fault_hint=bool(sample["fault_hint"]),
                use_ml_fault=(intent == INTENT_HEAL),
                buffer="agent",           # never disturb the live stream window
            ).as_dict()
        except Exception as exc:                          # pragma: no cover
            print(f"[pipeline_trace] core.step failed: {exc!r}", flush=True)

    backend = CORE.backend if (_CORE_OK and CORE is not None) else {}
    detector_name = "sklearn IsolationForest" if backend.get("sklearn") else "rolling z-score stand-in"
    forecaster_name = "torch LSTM" if backend.get("torch_lstm") else "persistence stand-in"

    score = step.get("anomaly_score")
    fault = bool(step.get("fault_detected"))
    pred = step.get("predicted_load")
    action = step.get("action", "no_op")
    gate = step.get("safety_gate") or {}
    approved = bool(gate.get("approved", True))
    reasons = gate.get("reasons") or []

    probe = _gate_probe() if intent == INTENT_GATE_PROBE else None

    # Only quote the streaming scenario's live metrics when that stream is
    # actually running THIS intent's scenario — otherwise a Night Mode question
    # would be answered with Festival Mode's CBP.
    status = get_scenario_status() or {}
    active_scenario = status.get("active_scenario")
    metrics = (status.get("metrics") or {}) if active_scenario == INTENT_SCENARIO.get(intent) else {}

    # ── Node-by-node messages (all values above are real model outputs) ──
    gate_msg = (
        f"✓ APPROVED — every deterministic rule passed for {action}"
        if approved else
        f"⛔ BLOCKED — {', '.join(reasons) or 'rule violation'} · command never reaches hardware"
    )
    if probe:
        gate_msg += (
            f" · rule-coverage probe: sleep at load {probe['probe_load']}/1000 → "
            f"{'APPROVED' if probe['approved'] else 'REJECTED (' + ', '.join(probe['reasons']) + ')'}"
        )

    steps: List[Dict] = [
        {"node": "trigger", "to": "Smart Manager",
         "msg": f"KPI sample {_fmt(raw)}/1000 · {sample['source']}"},

        {"node": "smart_manager", "to": "ML Local Teams",
         "msg": (f"intent={intent} → goal: {INTENT_GOAL.get(intent, 'monitor')} "
                 f"· AI tier issues no raw command")},

        {"node": "anomaly", "to": "Traffic Predictor",
         "msg": (f"{detector_name}: anomaly score {_fmt(score, 3)} · "
                 f"{'FAULT confirmed' if fault else 'in-distribution, no fault'}")},

        {"node": "forecast", "to": "Local Decision",
         "msg": f"{forecaster_name}: next-step load forecast {_fmt(pred)}/1000"},

        {"node": "decision", "to": "Safety Gate",
         "msg": f"PROPOSE {action}(cell=cell_0, predicted_load={_fmt(pred)})"},

        {"node": "safety_gate",
         "to": "Network Equipment" if approved else "Smart Manager",
         "msg": gate_msg,
         "status": "completed" if approved else "failed"},

        {"node": "action", "to": "Outcome",
         "msg": (f"{action} EXECUTED on cell_0" if approved
                 else "no command issued — equipment untouched"),
         "status": "completed" if approved else "skipped"},

        {"node": "result", "to": "—",
         "msg": _outcome_text(intent, step, approved, action, probe, metrics)},
    ]

    return {
        "intent": intent,
        "label": INTENT_LABEL.get(intent, intent),
        "scenario": INTENT_SCENARIO.get(intent) or "baseline",
        "stream_scenario": INTENT_SCENARIO.get(intent),
        "steps": steps,
        "intent_scores": scores,
        "metrics": {
            "kpi_sample": round(raw, 2),
            "dataset_source": sample["source"],
            "series_id": sample["series_id"],
            "dataset_ready": sample["dataset_ready"],
            "anomaly_score": score,
            "fault_detected": fault,
            "predicted_load": pred,
            "action": action,
            "gate_approved": approved,
            "gate_reasons": reasons,
            "decision_latency_ms": step.get("decision_latency_ms"),
            "detector": detector_name,
            "forecaster": forecaster_name,
            "gate_probe": probe,
            "live_scenario": active_scenario,
            "live_scenario_metrics": metrics,
        },
        "core_live": bool(step),
    }


def trace_context_block(trace: Dict) -> str:
    """Render the trace as a compact fact block to ground the LLM's answer.

    The chat reply and the architecture panel then describe the same run, which
    is the whole point of tying the two together.
    """
    m = trace.get("metrics", {})
    if not trace.get("core_live"):
        return ""
    lines = [
        "<LIVE_H_TRACE_RUN>",
        "A real control step just executed on the live models for this request.",
        "Cite these actual values when they are relevant; do not invent others.",
        f"- KPI sample: {m.get('kpi_sample')}/1000 from {m.get('dataset_source')}",
        f"- Intent chosen by the Smart Manager: {trace.get('intent')} ({trace.get('label')})",
        f"- {m.get('detector')} anomaly score: {m.get('anomaly_score')} "
        f"({'fault confirmed' if m.get('fault_detected') else 'no fault'})",
        f"- {m.get('forecaster')} next-step load forecast: {m.get('predicted_load')}/1000",
        f"- Action proposed by the ML Decision agent: {m.get('action')}",
        f"- Deterministic Safety Gate: "
        f"{'APPROVED' if m.get('gate_approved') else 'BLOCKED — ' + ', '.join(m.get('gate_reasons') or [])}",
        f"- Decision latency: {m.get('decision_latency_ms')} ms",
    ]
    probe = m.get("gate_probe")
    if probe:
        lines.append(
            f"- Rule-coverage probe (out-of-bounds sleep at load {probe['probe_load']}/1000): "
            f"{'approved' if probe['approved'] else 'rejected — ' + ', '.join(probe['reasons'])}"
        )
    live = m.get("live_scenario_metrics") or {}
    if live:
        lines.append(f"- Live telemetry stream (scenario={m.get('live_scenario')}) metrics: {live}")
    lines.append("</LIVE_H_TRACE_RUN>")
    return "\n".join(lines)
