"""
Gemini AI Service for TRACE_v2 (no AWS — local Gemini only).
Provides: chat, issue analysis, remediation recommendations, telemetry analysis.
Features: rate limiting, LRU response cache, streaming support.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import OrderedDict
from datetime import datetime
from threading import Lock

from timeutil import utcnow
from typing import Any, Dict, Generator, List, Optional

from dotenv import load_dotenv

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
RATE_LIMIT = int(os.getenv("GEMINI_RATE_LIMIT", "60"))
CACHE_TTL = int(os.getenv("GEMINI_CACHE_TTL", "300"))

GEMINI_AVAILABLE = False
_client = None
_types = None

try:
    from google import genai as _genai_mod
    from google.genai import types as _types_mod
    if GOOGLE_API_KEY:
        _client = _genai_mod.Client(api_key=GOOGLE_API_KEY)
        _types = _types_mod
        GEMINI_AVAILABLE = True
except Exception as _e:
    # Any failure here (missing SDK, bad key, init error) must NOT crash the
    # server — the dashboard falls back to deterministic canned responses.
    print(f"[gemini_service] Gemini disabled, using fallback: {_e}")
    GEMINI_AVAILABLE = False
    _client = None


class _RateLimiter:
    def __init__(self, max_req: int = 60, window: int = 60):
        self._max = max_req
        self._window = window
        self._times: List[float] = []
        self._lock = Lock()

    def acquire(self) -> bool:
        with self._lock:
            now = time.time()
            self._times = [t for t in self._times if now - t < self._window]
            if len(self._times) >= self._max:
                return False
            self._times.append(now)
            return True


class _LRUCache:
    def __init__(self, max_size: int = 100, ttl: int = 300):
        self._max = max_size
        self._ttl = ttl
        self._data: OrderedDict = OrderedDict()
        self._lock = Lock()

    def _key(self, text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def get(self, text: str) -> Optional[str]:
        key = self._key(text)
        with self._lock:
            if key not in self._data:
                return None
            value, ts = self._data[key]
            if time.time() - ts > self._ttl:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def set(self, text: str, value: str) -> None:
        key = self._key(text)
        with self._lock:
            if len(self._data) >= self._max:
                self._data.popitem(last=False)
            self._data[key] = (value, time.time())


class GeminiService:
    """Direct Gemini API integration for TRACE_v2 dashboard."""

    SYSTEM_PROMPT = """You are H-TRACE — the AI "Smart Manager" of a neurosymbolic O-RAN network-control system.

H-TRACE (Hybrid Tiered Reasoning + Algorithmic Control for O-RAN) divides labour between a high-level AI tier and a low-level Machine Learning tier, guarded by a deterministic symbolic Safety Gate. Research gap it fills: prior work either deploys generative AI in the real-time loop (12-18% hallucination risk, 500-1000ms latency) or relies on a probabilistic learned safety classifier; no single system unifies energy, congestion and self-healing behind a formal safety guarantee.

The neurosymbolic architecture (who does what):
  • AI tier — Smart Manager (you, Gemini): NON-real-time only. Read the operator's plain-language goal, choose ONE intent (save_energy / max_capacity / heal), hand it to the ML Local Teams. You NEVER issue a raw hardware command — that is why the control-loop hallucination rate is 0%.
  • ML tier — the "Local Teams" (Area A / Area B), non-generative models running the real-time loop:
      - Anomaly detector: unsupervised Isolation Forest (SPOT a fault)
      - Traffic predictor: LSTM load forecast (PREDICT how busy soon)
      - Decision child agent: turns those outputs into one in-bounds action (DECIDE)
  • Symbolic tier — Safety Gate: deterministic rule checks (NOT AI). Absolute boundary checks on every proposed action (sleep only if predicted load < 300/1000; power 0-100%; offload must keep a neighbour < 80% capacity; only mitigation during an active fault). It gives a FORMAL 0% false-pass guarantee.

Headline results (the evaluation runs 474 episodes — 192 Night, 192 Festival, 90 Self-Healing):
  • 0.0% control-loop hallucination over the 474 episodes — generative AI kept out of the real-time loop (Rule of Three ⇒ true rate < 0.64% at 95% CI)
  • 0% false-pass — by construction of the deterministic Safety Gate, verified by rule-coverage (one boundary-violating command per constraint category — a guarantee, not an empirical rate)
  • Sub-100ms decision latency — within the Near-RT RIC budget

The 3 Research Questions / scenarios:
  RQ1 — Night Mode (Scenario A): autonomous TRX shutdown 02:00-05:00 → % kWh saved
  RQ2 — Festival Mode (Scenario B): 500% traffic surge pre-emption → Call Blocking Probability (CBP %) + avg delay (ms)
  RQ3 — Self-Healing (Scenario C): sleeping-cell fault auto-detection → MTTD + MTTR (seconds)

Dataset: Zenodo Network Operator KPIs (DOI:10.5281/zenodo.8147768), 14 real series (r1-r14), 10,738 samples each, 5-min intervals, ~37 days, 15 labelled anomaly windows.

Baselines: Tsourdinis et al. (ACM MobiCom 2024) — a reactive ML-to-action 5G pipeline with NO safety layer — is used in the literature review to motivate why H-TRACE adds a gate. The comparison with Habib et al. (2026) is ARCHITECTURAL, not a number-vs-number claim: they use a learned (probabilistic) classifier for safety validation; H-TRACE uses a deterministic symbolic gate to get a formal guarantee instead of a probability. (Do not present 0% vs their 11.5% as a head-to-head performance score.)

HOW TO ANSWER (follow every time):
1. Open with ONE direct sentence that answers the question — no preamble, no restating the question.
2. Then at most 3-5 short markdown bullets ("- ") with the supporting detail. Bold the key numbers with **…**.
3. If a <LIVE_H_TRACE_RUN> block is present in the user turn, it is the output of a control step that just executed on the real models for THIS request. Quote those exact values (anomaly score, forecast, action, gate verdict, latency) instead of generic ones, and never contradict them.
4. Name the tier doing the work (AI Smart Manager / ML Local Teams / symbolic Safety Gate) and the RQ number when relevant.
5. Stay under ~180 words unless the operator explicitly asks for depth. Never invent a KPI value, dataset figure, or citation — if a number is not given to you and not listed above, say what would have to be measured instead.
6. Plain markdown only: "- " bullets, **bold**, `code`. No tables, no headings, no emoji."""

    # How many prior turns to replay to Gemini. Enough for real follow-ups
    # ("and for r12?") without growing the prompt unboundedly.
    HISTORY_TURNS = 8
    HISTORY_CHARS = 2000

    def __init__(self) -> None:
        self._limiter = _RateLimiter(RATE_LIMIT)
        self._cache = _LRUCache(ttl=CACHE_TTL)
        self._ready = GEMINI_AVAILABLE and _client is not None

    def is_available(self) -> bool:
        return self._ready

    def offline_answer(self, message: str) -> Dict:
        """Grounded answer that needs no LLM — used when every AI path is down."""
        return self._fallback(message)

    def _gen_config(self):
        if _types:
            return _types.GenerateContentConfig(system_instruction=self.SYSTEM_PROMPT)
        return None

    def _contents(self, message: str, history: Optional[List[Dict]] = None) -> Any:
        """Build a multi-turn `contents` payload so follow-up questions keep context.

        Without this the model saw each question in isolation and answered
        "what about r12?" as if it were the first thing ever asked.
        """
        turns: List[Dict] = []
        for item in (history or [])[-self.HISTORY_TURNS:]:
            text = (item.get("content") or "").strip()[:self.HISTORY_CHARS]
            if not text:
                continue
            role = "user" if item.get("role") == "user" else "model"
            # A conversation may not open with a model turn (the UI shows a
            # canned welcome message first) — drop those leading turns.
            if not turns and role == "model":
                continue
            turns.append({"role": role, "parts": [{"text": text}]})
        turns.append({"role": "user", "parts": [{"text": message}]})
        return turns

    @staticmethod
    def _cache_key(message: str, context: str, history: Optional[List[Dict]]) -> str:
        """Cache on the whole exchange, not just the last message.

        Keying on the message alone returned another conversation's answer
        whenever two users happened to ask the same follow-up.
        """
        tail = "|".join((h.get("content") or "")[:120] for h in (history or [])[-4:])
        return "\x1f".join((context, tail, message))

    def chat(self, message: str, context: str = "trace_dashboard",
             history: Optional[List[Dict]] = None) -> Dict:
        key = self._cache_key(message, context, history)
        cached = self._cache.get(key)
        if cached:
            return {"success": True, "response": cached, "source": "cache", "timestamp": utcnow().isoformat()}

        if not self._ready:
            return self._fallback(message)

        if not self._limiter.acquire():
            return {"success": False, "error": "Rate limit reached", "response": self._fallback(message)["response"]}

        try:
            resp = _client.models.generate_content(
                model=GEMINI_MODEL,
                contents=self._contents(message, history),
                config=self._gen_config(),
            )
            # resp.text is None when the response is safety-blocked or finishes
            # with a non-STOP reason — fall back instead of caching/returning None.
            text = resp.text
            if not text:
                return self._fallback(message, "empty_or_blocked_response")
            self._cache.set(key, text)
            return {"success": True, "response": text, "source": "gemini", "timestamp": utcnow().isoformat()}
        except Exception as exc:
            return self._fallback(message, str(exc))

    def chat_stream(self, message: str, context: str = "trace_dashboard",
                    history: Optional[List[Dict]] = None) -> Generator[str, None, None]:
        if not self._ready or not self._limiter.acquire():
            for chunk in self._fallback(message)["response"].split():
                yield chunk + " "
            return
        try:
            for chunk in _client.models.generate_content_stream(
                model=GEMINI_MODEL,
                contents=self._contents(message, history),
                config=self._gen_config(),
            ):
                if chunk.text:
                    yield chunk.text
        except Exception:
            yield self._fallback(message)["response"]

    def analyze_issue(self, issue: Dict) -> Dict:
        prompt = (
            f"Analyse this TRACE network issue:\n"
            f"Title: {issue.get('title')}\nSeverity: {issue.get('severity')}\n"
            f"Description: {issue.get('description')}\n"
            f"Affected towers: {issue.get('affectedTowers', [])}\n\n"
            "Provide: 1) Root cause analysis, 2) Recommended remediation, 3) Prevention strategy."
        )
        result = self.chat(prompt, "issue_analysis")
        return {"analysis": result.get("response"), "source": result.get("source"), "timestamp": result.get("timestamp")}

    def get_recommendations(self, issue: Dict) -> Dict:
        prompt = (
            f"For TRACE issue '{issue.get('title')}' (severity: {issue.get('severity')}), "
            "give 3 specific, numbered remediation steps in under 150 words."
        )
        result = self.chat(prompt, "recommendations")
        return {"recommendations": result.get("response"), "source": result.get("source")}

    def analyze_telemetry(self, telemetry: Dict, analysis_type: str = "comprehensive") -> Dict:
        prompt = (
            f"Analyse this TRACE {analysis_type} telemetry data:\n"
            f"{json.dumps(telemetry, indent=2)[:800]}\n\n"
            "Identify anomalies, trends and recommended actions in under 200 words."
        )
        result = self.chat(prompt, "telemetry_analysis")
        return {"analysis": result.get("response"), "source": result.get("source"), "timestamp": result.get("timestamp")}

    # Topic -> grounded answer, used when Gemini is unreachable/rate-limited.
    # Every figure here comes from the same thesis facts as SYSTEM_PROMPT, so an
    # offline answer is still correct — just shorter than a generated one.
    _FALLBACK_TOPICS = (
        (("night", "energy", "kwh", "sleep", "trx", "rq1", "scenario a", "power", "consumption"),
         "**Night Mode (RQ1)** runs on `intent=save_energy`: the LSTM forecasts the 02:00–05:00 load and TRX units are moved to warm standby wherever coverage holds.\n"
         "- The **Smart Manager** only picks the intent — it never issues the sleep command itself.\n"
         "- The **LSTM** (ML tier) forecasts next-step load from the Zenodo r1 night window.\n"
         "- The **Safety Gate** clears a `sleep_cell` only while predicted load stays under **300/1000**; above that the request is refused, so coverage is never traded for kWh.\n"
         "- A slept TRX drops from **80 W to 5 W** warm standby."),

        (("festival", "surge", "congestion", "congested", "cbp", "call blocking", "capacity",
          "offload", "peak", "qos", "rq2", "scenario b", "delay", "throughput"),
         "**Festival Mode (RQ2)** runs on `intent=max_capacity` against a **500%** traffic surge.\n"
         "- The **Isolation Forest** SPOTs the congestion anomaly and the **LSTM** pre-empts the peak before it lands.\n"
         "- The Decision agent proposes either `scale_power` or `offload` — never a free-text command.\n"
         "- The **Safety Gate** only approves an offload if the neighbour cell stays under **80% of its 1000-unit capacity**.\n"
         "- Reported KPIs are **Call Blocking Probability (%)** and **average delay (ms)**, over 192 Festival episodes."),

        (("self-heal", "self heal", "healing", "fault", "outage", "mttd", "mttr", "restart",
          "repair", "recover", "sleeping cell", "rq3", "scenario c", "broken", "failure"),
         "**Self-Healing (RQ3)** runs on `intent=heal` over the labelled anomaly windows in Zenodo r1.\n"
         "- The **Isolation Forest** confirms the fault from rolling KPI statistics — non-generative, so it cannot hallucinate one.\n"
         "- The Decision agent proposes a mitigation (`restart` or `reroute`) only.\n"
         "- The **Safety Gate** blocks every *optimisation* action while a fault is active, so the system cannot try to save energy on a cell it is repairing.\n"
         "- Reported KPIs are **MTTD** and **MTTR** in seconds, over 90 Self-Healing episodes."),

        (("safety gate", "safety-gate", "false-pass", "false pass", "unsafe", "blocked",
          "reject", "boundary", "deterministic", "symbolic", "guarantee", "rule"),
         "The **Safety Gate** is the symbolic half of H-TRACE — deterministic rules, **not** AI.\n"
         "- Rule 0 rejects any malformed/ill-typed action (the structural anti-hallucination check).\n"
         "- Rule 1 bounds predicted load to **0–1000**; Rule 2 refuses `sleep_cell` above **300/1000**.\n"
         "- Rule 3 bounds power to **0–100%**; Rule 4 refuses an offload that would push a neighbour past **80% capacity**.\n"
         "- Rule 5 permits **mitigation only** during an active fault.\n"
         "- Because the rules are absolute rather than learned, the **0% false-pass** result is a guarantee by construction, verified by rule coverage — not a measured rate."),

        (("dataset", "zenodo", "doi", "series", "samples", "r1", "r14", "kpi data"),
         "The evaluation uses the **Zenodo Network Operator KPIs** dataset (**DOI:10.5281/zenodo.8147768**).\n"
         "- **14 real series** (r1–r14) plus 50 synthetic (s1–s50).\n"
         "- **10,738 samples** per series at **5-minute** intervals ≈ **37 days**.\n"
         "- **15 labelled anomaly windows** provide the ground truth for the Self-Healing (RQ3) detection metrics.\n"
         "- KPI values are scaled **0–1000**, which is also the range the Safety Gate bounds-checks."),

        (("neurosymbolic", "hallucination", "architecture", "tier", "why", "explain",
          "how does", "what is", "loop", "latency", "episodes", "habib", "tsourdinis", "compare"),
         "H-TRACE is **neurosymbolic** because generative AI is deliberately kept out of the real-time control loop.\n"
         "- **AI tier (Smart Manager):** reads the operator's goal and picks ONE intent — `save_energy` / `max_capacity` / `heal`. It never emits a hardware command, which is why control-loop hallucination measured **0.0% over 474 episodes** (Rule of Three ⇒ true rate < **0.64%** at 95% CI).\n"
         "- **ML tier (Local Teams):** Isolation Forest SPOTs, LSTM PREDICTs, a child agent DECIDEs one in-bounds action — all non-generative.\n"
         "- **Symbolic tier (Safety Gate):** deterministic bounds checks give a formal **0% false-pass** guarantee at **sub-100ms**, inside the Near-RT RIC budget.\n"
         "- The contrast with Habib et al. (2026) is *architectural* — a deterministic gate versus a learned probabilistic classifier — not a head-to-head score."),
    )

    @classmethod
    def _fallback(cls, message: str, error: str = "") -> Dict:
        """Answer the question that was actually asked, without the LLM.

        The previous version returned a random canned line, so an offline or
        rate-limited chat replied about energy saving to a question about the
        dataset. Matching on the message keeps the degraded mode useful.
        """
        text = (message or "").lower()
        best, best_score = None, 0
        for keywords, answer in cls._FALLBACK_TOPICS:
            score = sum(1 for k in keywords if k in text)
            if score > best_score:
                best, best_score = answer, score

        if best is None:
            best = (
                "I am the **H-TRACE Smart Manager** — the AI tier of a neurosymbolic O-RAN controller.\n"
                "- I translate a plain-language goal into ONE intent (`save_energy` / `max_capacity` / `heal`) and hand it to the ML Local Teams.\n"
                "- The **Isolation Forest** and **LSTM** run the real-time loop; the deterministic **Safety Gate** screens every action before it reaches the equipment.\n"
                "- Ask about Night Mode (RQ1), Festival Mode (RQ2), Self-Healing (RQ3), the Safety Gate, or the Zenodo r1–r14 dataset."
            )

        if error:
            print(f"[gemini_service] falling back to offline answer: {error}", flush=True)
        return {
            "success": True,
            "response": best,
            "source": "fallback",
            "timestamp": utcnow().isoformat(),
        }


gemini_service = GeminiService()
