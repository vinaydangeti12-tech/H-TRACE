# H-TRACE — Demonstrator Application (Flask/SocketIO + React)

Interactive demonstrator for the H-TRACE neurosymbolic O-RAN controller. It replays
the Network Operator KPI dataset live and streams, per region, the KPI series,
Isolation-Forest detections, edge decisions and Safety-Gate verdicts, with operator
chat routed through the Gemini Regional Coordinator.

Corresponds to the demonstrator deliverable described in Sections 4.7 and 5 of the report.

---

## Requirements

- **Python 3.10+** (developed and tested on 3.12)
- **Node.js 18+** (tested on Node 24)
- A **Google Gemini API key** (optional — see note below)

---

## 0. Quick start (Windows) — `start.bat`

```bat
app\start.bat
```

That is the whole thing. On a machine with nothing installed it will:

1. verify Python 3.10+ and Node 18+ are on `PATH`;
2. create the project-root `.env` from `.env.example` if it is missing;
3. install the Python packages — into a project-root `.venv` unless the current
   interpreter already has them — from [`requirements.txt`](requirements.txt)
   in this folder (the demonstrator subset; no jupyter/matplotlib/pandas);
4. run `npm install` in `client/` on the first run;
5. start the backend, **wait until the API actually answers**, then start Vite;
6. open <http://localhost:5173>.

Backend and dashboard each get their own console window — close those two to
stop the demo. Re-running `start.bat` while they are up reuses them instead of
starting a second copy. Pass `--no-browser` to skip opening the browser.

First run takes a few minutes (torch is a ~120 MB download); later runs start in
seconds. If pip fails on a very long `torch\include\...` path, the project is too
deep for Windows' 260-character path limit — move it somewhere shorter.

The manual steps below are the same thing done by hand (and the route to follow
on macOS/Linux).

---

## 1. Backend (Flask + SocketIO)

> **Important:** the backend must be started from **inside the `server/` folder**.
> Its modules use flat imports (e.g. `from timeutil import utcnow`), so running it
> from `app/` will fail with `ModuleNotFoundError: No module named 'timeutil'`.

```bash
pip install -r requirements.txt       # app/requirements.txt — demonstrator only
cd server
python app.py
```

(`../requirements.txt` at the project root works too — it is the same set plus
the notebook-only packages.)

The API and WebSocket server start on **http://localhost:8000**
(override with the `PORT` environment variable).

On startup it prints a banner confirming which tiers loaded, e.g.:

```
  AI · Smart Manager (Principal) : OK
  Google ADK                     : OK
  Gemini (AI tier)               : OK
  ML Local Teams                 : Isolation Forest + LSTM
  Symbolic Safety Gate           : Deterministic (0% false-pass)
```

### API key

The `.env` file lives at the **project root**, next to `.env.example` — not inside
`app/` or `server/`. `load_dotenv()` walks up from the module's folder, so the
backend finds it automatically when started from `server/`.

```bash
# from the project root
copy .env.example .env      # Windows
cp .env.example .env        # macOS/Linux
```

Then set `GOOGLE_API_KEY=<your key>` in `.env`
(get one free at <https://aistudio.google.com/apikey>).

`.env` must never be committed or shared. **If no key is set the application still
runs** — the Coordinator falls back to a deterministic keyword intent mapper, so the
ML tiers and the Safety Gate work exactly as described in the report.

---

## 2. Frontend (React + Vite)

In a **second terminal**:

```bash
cd client
npm install
npm run dev
```

Open **http://localhost:5173**. The dev server proxies `/api` and `/socket.io`
to the backend on port 8000, so start the backend first.

For a production build:

```bash
npm run build     # outputs to client/dist/
npm run preview
```

---

## 3. What to look at in the demo

| View | What it shows |
|------|---------------|
| **Dashboard / Streaming telemetry** | Live KPI replay per region with Isolation-Forest anomaly flags |
| **Scenario control** | Switch between the three scenarios: Night, Festival, Self-Healing |
| **Issue command centre / Resolution timeline** | Edge decisions and the action taken per detected fault |
| **Safety-Gate verdicts** | Every proposed action with PASS/BLOCK and the **rule identifier that fired** — the audit trail |
| **Chat interface** | Type a plain-language operator request; the Gemini Coordinator maps it to one of `save_energy` / `max_capacity` / `heal` |

The Safety Gate is deterministic: the same action and state always produce the same
verdict, and every block is logged with its rule ID.

---

## Layout

```
app/
  server/            Flask + SocketIO backend  (run app.py from HERE)
    app.py             API + WebSocket entrypoint (port 8000)
    scenario_engine.py live replay + scenario switching
    agent_bridge.py    bridge to the ADK agent layer
    gemini_service.py  Gemini intent translation
    data_loader.py     KPI dataset replay
    timeutil.py        shared time helper
  agents/            Google ADK agent hierarchy
    principal_agent/           Smart Manager (non-real-time)
    regional_coordinator/      Coordinator + edge agents
      edge_agents/             monitoring / prediction / decision / action / learning
    htrace_core.py             detector + predictor + Safety Gate core
  client/            React + Vite dashboard (port 5173)
  requirements.txt   Demonstrator-only Python deps (subset of the root file)
  start.bat          One-click launcher (Windows)
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'timeutil'` | You started the backend from the wrong folder — `cd server` first |
| Dashboard loads but no data | Backend isn't running, or not on port 8000 |
| `Gemini (AI tier): Not available` in the banner | No `GOOGLE_API_KEY` found in the project-root `.env` — the app still runs with the keyword fallback |
| `torch` install is very large | CPU-only wheel: `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
