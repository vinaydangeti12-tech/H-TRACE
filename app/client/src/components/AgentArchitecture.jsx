/**
 * AgentArchitecture — H-TRACE Neurosymbolic Flow Visualiser
 *
 * Renders the three H-TRACE tiers as a vertical flow:
 *   AI (Smart Manager · Gemini, non-real-time)
 *     → ML Local Teams (Isolation Forest "SPOT" + LSTM "PREDICT" + child "DECIDE")
 *       → Symbolic Safety Gate (deterministic rules, NOT AI)
 *         → Network Equipment → Outcome
 *
 * The panel is driven ENTIRELY by the chat next to it — it never animates on a
 * timer of its own. `phase` says where the current request is, and `trace` is
 * the real run returned by POST /api/chat (real Isolation Forest / LSTM /
 * Safety Gate values, one entry per node). Idle means idle: no question asked,
 * nothing pretending to run.
 */

import { useState, useEffect, useRef, useCallback } from 'react';
import {
  Box, Paper, Typography, Chip, IconButton,
  LinearProgress,
} from '@mui/material';
import HubIcon              from '@mui/icons-material/Hub';
import RadarIcon            from '@mui/icons-material/Radar';
import TrendingUpIcon       from '@mui/icons-material/TrendingUp';
import GavelIcon            from '@mui/icons-material/Gavel';
import ShieldIcon           from '@mui/icons-material/Shield';
import ElectricBoltIcon     from '@mui/icons-material/ElectricBolt';
import ErrorIcon            from '@mui/icons-material/Error';
import SyncIcon             from '@mui/icons-material/Sync';
import SignalCellularAltIcon from '@mui/icons-material/SignalCellularAlt';
import ActivityIcon         from '@mui/icons-material/GraphicEq';
import ChatIcon             from '@mui/icons-material/Chat';
import NightlightIcon       from '@mui/icons-material/Nightlight';
import CelebrationIcon      from '@mui/icons-material/Celebration';
import HealingIcon          from '@mui/icons-material/Healing';
import NetworkCheckIcon     from '@mui/icons-material/NetworkCheck';
import ExpandMoreIcon       from '@mui/icons-material/ExpandMore';
import EmojiObjectsIcon     from '@mui/icons-material/EmojiObjects';

// ─── Agent Definitions ────────────────────────────────────────────────────────

const AGENTS = {
  trigger:      { id: 'trigger',      label: 'KPI Telemetry',     sublabel: 'Equipment · Zenodo r1–r14',     icon: SignalCellularAltIcon, type: 'endpoint',     tools: [] },
  smart_manager:{ id: 'smart_manager',label: 'Smart Manager',     sublabel: 'AI · Gemini intent (non-RT)',   icon: HubIcon,               type: 'orchestrator', tools: ['ClassifyIntent','AssignAreaGoals','SuperviseHealing'] },
  anomaly:      { id: 'anomaly',      label: 'Anomaly Detector',  sublabel: 'ML · Isolation Forest (SPOT)',  icon: RadarIcon,             type: 'edge',         tools: ['ScoreKPI','SpotFault','FlagAnomaly'],          parallel: true },
  forecast:     { id: 'forecast',     label: 'Traffic Predictor', sublabel: 'ML · LSTM forecast (PREDICT)',  icon: TrendingUpIcon,        type: 'edge',         tools: ['PredictLoad','SleepWindow','PeakAhead'],       parallel: true },
  decision:     { id: 'decision',     label: 'Local Decision',    sublabel: 'ML child agent (DECIDE)',       icon: GavelIcon,             type: 'decision',     tools: ['ChooseAction','BuildCommand'] },
  safety_gate:  { id: 'safety_gate',  label: 'Safety Gate',       sublabel: 'Deterministic rules · NOT AI',  icon: ShieldIcon,            type: 'safety',       tools: ['CheckSleepLoad','BoundPower','LimitOffload','BlockOnFault'] },
  action:       { id: 'action',       label: 'Network Equipment', sublabel: 'Cell towers · TRX / antennas',  icon: ElectricBoltIcon,      type: 'edge',         tools: ['SetTRXPower','AdjustHandover','RestartCell'] },
  result:       { id: 'result',       label: 'Outcome',           sublabel: 'kWh / CBP / MTTD+MTTR',         icon: EmojiObjectsIcon,      type: 'endpoint',     tools: [] },
};

const FLOW_ROWS = [
  { nodes: ['trigger'],            label: null,                   divider: null },
  { nodes: ['smart_manager'],      label: 'AI · NON-REAL-TIME',   divider: 'amber' },
  { nodes: ['anomaly','forecast'], label: 'ML LOCAL TEAMS',       divider: 'amber' },
  { nodes: ['decision'],           label: null,                   divider: null },
  { nodes: ['safety_gate'],        label: 'SYMBOLIC SAFETY GATE', divider: 'red' },
  { nodes: ['action'],             label: null,                   divider: null },
  { nodes: ['result'],             label: null,                   divider: null },
];

// Node order used while the AI tier is still thinking and for the (rare) case
// where a reply arrives with no trace attached.
const NODE_ORDER = ['trigger','smart_manager','anomaly','forecast','decision','safety_gate','action','result'];

// Where the visible "to" label for a node comes from before the real trace lands.
const FALLBACK_TO = {
  trigger: 'Smart Manager', smart_manager: 'ML Local Teams', anomaly: 'Traffic Predictor',
  forecast: 'Local Decision', decision: 'Safety Gate', safety_gate: 'Network Equipment',
  action: 'Outcome', result: '—',
};

// Steps replayed at this cadence once the backend trace arrives. The real ML
// decisions are sub-100ms; this is purely so the operator can read the chain.
const STEP_MS = 620;

// Type → color tokens
const TYPE_TOKEN = {
  endpoint:    { grad: 'linear-gradient(135deg,#2563eb,#3b82f6)', glow: '#2563eb40', chip: '#eff6ff', chipBorder: '#bfdbfe', chipText: '#1d4ed8' },
  orchestrator:{ grad: 'linear-gradient(135deg,#7c3aed,#a855f7)', glow: '#7c3aed40', chip: '#f5f3ff', chipBorder: '#ddd6fe', chipText: '#6d28d9' },
  router:      { grad: 'linear-gradient(135deg,#0284c7,#38bdf8)', glow: '#0284c740', chip: '#f0f9ff', chipBorder: '#bae6fd', chipText: '#0369a1' },
  edge:        { grad: 'linear-gradient(135deg,#059669,#34d399)', glow: '#05966940', chip: '#f0fdf4', chipBorder: '#bbf7d0', chipText: '#047857' },
  decision:    { grad: 'linear-gradient(135deg,#d97706,#fbbf24)', glow: '#d9770640', chip: '#fffbeb', chipBorder: '#fde68a', chipText: '#b45309' },
  safety:      { grad: 'linear-gradient(135deg,#dc2626,#f87171)', glow: '#dc262640', chip: '#fef2f2', chipBorder: '#fecaca', chipText: '#b91c1c' },
};

function getStatusColors(status, type) {
  const tk = TYPE_TOKEN[type] || TYPE_TOKEN.edge;
  if (status === 'active')    return { iconBg: tk.grad, glow: tk.glow, labelColor: '#0f172a', subColor: '#64748b', opacity: 1 };
  if (status === 'completed') return { iconBg: 'linear-gradient(135deg,#059669,#10b981)', glow: '#05966930', labelColor: '#047857', subColor: '#6ee7b7', opacity: 1 };
  if (status === 'failed')    return { iconBg: 'linear-gradient(135deg,#dc2626,#ef4444)', glow: '#dc262630', labelColor: '#b91c1c', subColor: '#fca5a5', opacity: 1 };
  if (status === 'skipped')   return { iconBg: '#e2e8f0', glow: 'none', labelColor: '#cbd5e1', subColor: '#e2e8f0', opacity: 0.5 };
  return                               { iconBg: '#e2e8f0', glow: 'none', labelColor: '#94a3b8', subColor: '#cbd5e1', opacity: 1 };
}

// ─── Animated vertical connector ─────────────────────────────────────────────

function Connector({ status, slim }) {
  const isA  = status === 'active';
  const isDone = status === 'completed';
  const lineColor = isA ? '#2563eb' : isDone ? '#059669' : status === 'failed' ? '#dc2626' : '#e2e8f0';

  return (
    <Box sx={{ pl: '19px', height: slim ? 8 : 16, flexShrink: 0, position: 'relative' }}>
      <Box sx={{
        width: 2, height: '100%',
        background: isA
          ? `linear-gradient(to bottom, ${lineColor}, ${lineColor}88)`
          : lineColor,
        borderRadius: 1,
        position: 'relative', overflow: 'hidden',
        transition: 'background 0.3s',
      }}>
        {isA && (
          <Box sx={{
            position: 'absolute', left: '50%', top: 0,
            transform: 'translateX(-50%)',
            width: 6, height: 6, borderRadius: '50%',
            bgcolor: lineColor,
            animation: 'flow-dot 0.9s ease-in-out infinite',
          }} />
        )}
      </Box>
    </Box>
  );
}

// ─── Agent node card ─────────────────────────────────────────────────────────

function NodeCard({ agent, status, isSelected, nodeRef, onClick, compact }) {
  const Icon = agent.icon;
  const sc   = getStatusColors(status, agent.type);
  const isA  = status === 'active';
  const isDone  = status === 'completed';
  const isFail  = status === 'failed';
  const iconSz  = compact ? 16 : 18;
  const circleSz = compact ? 34 : 40;

  return (
    <Box
      ref={nodeRef}
      onClick={() => onClick(agent)}
      sx={{
        display: 'flex', alignItems: 'center', gap: 1.5,
        px: 1, py: compact ? 0.6 : 0.8,
        borderRadius: 2,
        cursor: 'pointer',
        opacity: sc.opacity,
        bgcolor: isSelected ? `${sc.iconBg}18` : 'transparent',
        transition: 'background 0.2s, opacity 0.3s',
        '&:hover': { bgcolor: isSelected ? `${sc.iconBg}22` : '#f8fafc' },
      }}
    >
      {/* Circular icon */}
      <Box sx={{ position: 'relative', flexShrink: 0 }}>
        {isA && (
          <Box sx={{
            position: 'absolute', inset: -4, borderRadius: '50%',
            border: '2px solid currentColor',
            color: '#2563eb',
            opacity: 0.5,
            animation: 'agent-pulse-ring 1.8s ease-in-out infinite',
          }} />
        )}
        <Box sx={{
          width: circleSz, height: circleSz,
          borderRadius: '50%',
          background: sc.iconBg,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          boxShadow: isA || isDone ? `0 4px 14px ${sc.glow}` : 'none',
          transition: 'all 0.3s',
          position: 'relative', zIndex: 1,
        }}>
          {isA
            ? <SyncIcon className="agent-icon-spin" sx={{ fontSize: iconSz, color: '#fff' }} />
            : isFail
            ? <ErrorIcon sx={{ fontSize: iconSz, color: '#fff' }} />
            : <Icon sx={{ fontSize: iconSz, color: status === 'pending' || status === 'skipped' ? '#94a3b8' : '#fff' }} />
          }
        </Box>

        {/* Status dot */}
        <Box sx={{
          position: 'absolute', bottom: -1, right: -1,
          width: 9, height: 9, borderRadius: '50%',
          border: '1.5px solid white',
          bgcolor: isA ? '#2563eb' : isDone ? '#059669' : isFail ? '#dc2626' : '#e2e8f0',
          transition: 'background 0.3s',
        }}>
          {isA && (
            <Box className="agent-dot-ping" sx={{ position: 'absolute', inset: 0, borderRadius: '50%', bgcolor: '#2563eb' }} />
          )}
        </Box>
      </Box>

      {/* Labels */}
      <Box sx={{ flex: 1, minWidth: 0 }}>
        <Typography sx={{
          fontSize: compact ? '0.73rem' : '0.79rem',
          fontWeight: 700, lineHeight: 1.2,
          color: sc.labelColor,
          transition: 'color 0.3s',
        }}>
          {agent.label}
        </Typography>
        {!compact && (
          <Typography sx={{
            fontSize: '0.62rem', color: sc.subColor,
            lineHeight: 1.2, mt: 0.1,
            transition: 'color 0.3s',
          }}>
            {agent.sublabel}
          </Typography>
        )}
      </Box>

      {/* Status chip */}
      {(isA || isDone || isFail) && (
        <Chip
          label={isA ? 'Active' : isDone ? 'Done' : 'Failed'}
          size="small"
          sx={{
            height: 18, fontSize: '0.6rem', fontWeight: 700, flexShrink: 0,
            bgcolor: isA ? '#eff6ff' : isDone ? '#f0fdf4' : '#fef2f2',
            color: isA ? '#2563eb' : isDone ? '#059669' : '#dc2626',
            border: `1px solid ${isA ? '#bfdbfe' : isDone ? '#bbf7d0' : '#fecaca'}`,
          }}
        />
      )}
    </Box>
  );
}

// ─── Section divider label ────────────────────────────────────────────────────

function SectionLabel({ label, color }) {
  const [bg, text, border] = color === 'red'
    ? ['#fef2f2', '#b91c1c', '#fecaca']
    : ['#fffbeb', '#b45309', '#fde68a'];
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.75, pl: '19px', my: 0.5 }}>
      <Box sx={{ flex: 1, height: 1, bgcolor: border, borderRadius: 1 }} />
      <Typography sx={{
        fontSize: '0.56rem', fontWeight: 800, letterSpacing: '0.9px',
        color: text, px: 0.5, bgcolor: bg, borderRadius: 0.5, py: '1px',
      }}>
        {label}
      </Typography>
      <Box sx={{ flex: 1, height: 1, bgcolor: border, borderRadius: 1 }} />
    </Box>
  );
}

// ─── Main Component ───────────────────────────────────────────────────────────

const SCENARIO_META = {
  baseline:      { label: 'Baseline',   icon: <NetworkCheckIcon sx={{ fontSize: 11, color: '#2563eb' }} />, color: '#2563eb' },
  night_mode:    { label: 'Scenario A', icon: <NightlightIcon   sx={{ fontSize: 11, color: '#059669' }} />, color: '#059669' },
  festival_mode: { label: 'Scenario B', icon: <CelebrationIcon  sx={{ fontSize: 11, color: '#d97706' }} />, color: '#d97706' },
  self_healing:  { label: 'Scenario C', icon: <HealingIcon      sx={{ fontSize: 11, color: '#dc2626' }} />, color: '#dc2626' },
};

const INTENT_META = {
  gate_probe: { label: 'Gate probe', icon: <ShieldIcon sx={{ fontSize: 11, color: '#7c3aed' }} />, color: '#7c3aed' },
  monitor:    { label: 'Monitoring', icon: <NetworkCheckIcon sx={{ fontSize: 11, color: '#2563eb' }} />, color: '#2563eb' },
};

const ALL_PENDING = Object.fromEntries(Object.keys(AGENTS).map(id => [id, 'pending']));

/** Statuses at the moment `steps[index]` becomes the active node. */
export function statusesAtStep(base, steps, index) {
  const next = { ...base };
  // Every earlier node settles on the status the backend reported for it, so a
  // blocked Safety Gate stays red and the equipment it guarded stays skipped —
  // the diagram must never show a command that was never executed.
  for (let j = 0; j < index; j++) next[steps[j].node] = steps[j].status || 'completed';
  if (steps[index]) next[steps[index].node] = 'active';
  return next;
}

/** Terminal statuses once the replay has walked every step. */
export function statusesAtEnd(base, steps) {
  const next = { ...base };
  steps.forEach(s => { next[s.node] = s.status || 'completed'; });
  return next;
}

/** Nodes the backend did not touch are dimmed, not left looking pending. */
export function baseStatuses(steps) {
  const covered = new Set(steps.map(s => s.node));
  const base = { ...ALL_PENDING };
  Object.keys(AGENTS).forEach(id => { if (!covered.has(id)) base[id] = 'skipped'; });
  return base;
}

/**
 * @param {'idle'|'thinking'|'running'|'error'} phase  where the chat request is
 * @param {object|null} trace   pipeline trace from POST /api/chat
 * @param {string} question     the operator's request, echoed into the log
 */
export default function AgentArchitecture({ phase = 'idle', trace = null, question = '' }) {
  const [nodeStatuses,  setNodeStatuses]  = useState(ALL_PENDING);
  const [selectedAgent, setSelectedAgent] = useState(null);
  const [commLog,       setCommLog]       = useState([]);
  const [showComms,     setShowComms]     = useState(true);
  const [runState,      setRunState]      = useState('idle'); // idle | thinking | replaying | done | error
  const timerRef    = useRef(null);
  const nodeRefs    = useRef({});
  const commEndRef  = useRef(null);

  const clearTimer = () => { if (timerRef.current) { clearInterval(timerRef.current); timerRef.current = null; } };

  const pushLog = useCallback((from, to, msg) => {
    setCommLog(prev => [...prev.slice(-40), {
      id: `${Date.now()}-${Math.random()}`,
      from, to, msg,
      ts: new Date().toLocaleTimeString('en-US', { hour12: false }),
    }]);
  }, []);

  useEffect(() => { commEndRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [commLog]);

  useEffect(() => {
    const activeId = Object.keys(nodeStatuses).find(id => nodeStatuses[id] === 'active');
    if (activeId && nodeRefs.current[activeId]) {
      nodeRefs.current[activeId].scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [nodeStatuses]);

  // ── Phase: the operator just asked something. The AI tier is genuinely busy
  //    (the Gemini call is in flight), so only those two nodes light up — the
  //    ML tier has not run yet and must not pretend it has.
  useEffect(() => {
    if (phase !== 'thinking') return;
    clearTimer();
    setRunState('thinking');
    setCommLog([]);
    setNodeStatuses({ ...ALL_PENDING, trigger: 'completed', smart_manager: 'active' });
    pushLog('Operator', 'Smart Manager', question ? `REQUEST: ${question}` : 'REQUEST received');
    pushLog('Smart Manager', 'AI tier', 'Classifying operator intent (non-real-time)…');
  }, [phase, question, pushLog]);

  // ── Phase: the reply landed. Replay the REAL run the backend just executed.
  useEffect(() => {
    if (phase !== 'running' || !trace?.steps?.length) return;
    clearTimer();
    setRunState('replaying');

    const steps = trace.steps;
    const base  = baseStatuses(steps);

    let i = 0;
    const tick = () => {
      // One tick past the last step: settle every node on its reported status
      // and stop. There is no wrap-around — the run ends when the run ends.
      if (i >= steps.length) {
        clearTimer();
        setNodeStatuses(prev => statusesAtEnd(prev, steps));
        setRunState('done');
        return;
      }
      const step = steps[i];
      setNodeStatuses(prev => statusesAtStep(prev, steps, i));
      pushLog(AGENTS[step.node]?.label || step.node, step.to || FALLBACK_TO[step.node] || '—', step.msg);
      i += 1;
    };

    setNodeStatuses(base);
    timerRef.current = setInterval(tick, STEP_MS);
    tick();
    return clearTimer;
  }, [phase, trace, pushLog]);

  // ── Phase: the request failed — the AI tier is the node that faulted.
  useEffect(() => {
    if (phase !== 'error') return;
    clearTimer();
    setRunState('error');
    setNodeStatuses({ ...ALL_PENDING, trigger: 'completed', smart_manager: 'failed' });
    pushLog('Smart Manager', 'Operator', 'Request failed — backend unreachable. No action was proposed or executed.');
  }, [phase, pushLog]);

  // ── Phase: idle. Reset to a quiet, honest resting state.
  useEffect(() => {
    if (phase !== 'idle') return;
    clearTimer();
    setRunState('idle');
    setNodeStatuses(ALL_PENDING);
  }, [phase]);

  useEffect(() => clearTimer, []);

  const isActive   = Object.values(nodeStatuses).some(s => s === 'active');
  const stepNodes  = trace?.steps?.map(s => s.node) || NODE_ORDER;
  const doneCount  = stepNodes.filter(id => ['completed','failed','skipped'].includes(nodeStatuses[id])).length;
  const progress   = runState === 'idle' ? 0
    : runState === 'thinking' ? 12
    : stepNodes.length ? (doneCount / stepNodes.length) * 100
    : 0;

  const gateBlocked = trace?.metrics && trace.metrics.gate_approved === false;
  const sm = INTENT_META[trace?.intent]
    || SCENARIO_META[trace?.scenario]
    || SCENARIO_META.baseline;

  const headline =
    runState === 'idle'      ? 'Idle — ask the Smart Manager to start a run'
    : runState === 'thinking'? 'AI tier — classifying intent…'
    : runState === 'error'   ? 'Request failed'
    : runState === 'done'    ? (gateBlocked ? 'Run complete — Safety Gate blocked the action' : `Run complete · ${stepNodes.length} stages`)
    : `Running… ${doneCount}/${stepNodes.length}`;

  const connStatus = (rowIdx) => {
    if (rowIdx >= FLOW_ROWS.length - 1) return 'pending';
    const curStatuses  = FLOW_ROWS[rowIdx].nodes.map(id => nodeStatuses[id] || 'pending');
    const nextStatuses = FLOW_ROWS[rowIdx + 1].nodes.map(id => nodeStatuses[id] || 'pending');
    if (nextStatuses.some(s => s === 'active'))                                         return 'active';
    if (curStatuses.some(s => s === 'failed'))                                          return 'failed';
    if (curStatuses.every(s => s === 'completed') && nextStatuses.some(s => s !== 'pending')) return 'completed';
    return 'pending';
  };

  return (
    <Paper elevation={0} sx={{ height: '100%', display: 'flex', flexDirection: 'column', overflow: 'hidden', border: '1px solid #e8edf3' }}>

      {/* ── Header ── */}
      <Box sx={{ px: 2, py: 1.25, borderBottom: '1px solid #e8edf3', bgcolor: '#f8fafc', flexShrink: 0 }}>
        <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', mb: 0.75 }}>
          {/* Title */}
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, minWidth: 0 }}>
            <Box sx={{
              width: 28, height: 28, borderRadius: 1.5, flexShrink: 0,
              background: 'linear-gradient(135deg,#2563eb,#7c3aed)',
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              boxShadow: '0 2px 8px rgba(37,99,235,0.22)',
            }}>
              <ActivityIcon sx={{ color: 'white', fontSize: 15 }} />
            </Box>
            <Box sx={{ minWidth: 0 }}>
              <Typography sx={{ fontWeight: 700, fontSize: '0.8rem', color: '#0f172a', lineHeight: 1 }}>
                H-TRACE Architecture
              </Typography>
              <Typography noWrap sx={{ fontSize: '0.61rem', color: '#94a3b8', mt: 0.1 }}>
                {headline}
              </Typography>
            </Box>
          </Box>

          {/* Live badge — only while a real run is in flight */}
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.75, flexShrink: 0 }}>
            {isActive && (
              <Chip label="Live" size="small" sx={{
                height: 18, fontSize: '0.6rem', fontWeight: 700,
                bgcolor: '#f0fdf4', border: '1px solid #bbf7d0', color: '#047857',
              }} />
            )}
            <Chip
              label={runState === 'idle' ? 'Idle' : runState === 'done' ? 'Complete' : runState === 'error' ? 'Error' : 'Chat-driven'}
              size="small"
              sx={{
                height: 18, fontSize: '0.6rem', fontWeight: 700,
                bgcolor: runState === 'error' ? '#fef2f2' : '#f1f5f9',
                border: `1px solid ${runState === 'error' ? '#fecaca' : '#e2e8f0'}`,
                color: runState === 'error' ? '#b91c1c' : '#64748b',
              }}
            />
          </Box>
        </Box>

        {/* Scenario badge + progress */}
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5, mr: 0.5 }}>
            {sm.icon}
            <Typography sx={{ fontSize: '0.63rem', color: sm.color, fontWeight: 600 }}>
              {runState === 'idle' ? 'No active run' : sm.label}
            </Typography>
          </Box>
          <LinearProgress
            variant="determinate"
            value={progress}
            sx={{
              flex: 1, height: 3, borderRadius: 2,
              bgcolor: '#f1f5f9',
              '& .MuiLinearProgress-bar': { bgcolor: gateBlocked ? '#dc2626' : sm.color, borderRadius: 2 },
            }}
          />
          <Typography sx={{ fontSize: '0.58rem', color: '#94a3b8', ml: 0.5 }}>
            {Math.round(progress)}%
          </Typography>
        </Box>
      </Box>

      {/* ── Flow diagram ── */}
      <Box sx={{ flex: 1, overflowY: 'auto', overflowX: 'hidden', px: 1.5, pt: 1.5, pb: 1 }}>
        {FLOW_ROWS.map((row, rowIdx) => {
          const isParallel = row.nodes.length > 1;
          const isLast     = rowIdx === FLOW_ROWS.length - 1;
          const cs         = connStatus(rowIdx);

          return (
            <Box key={rowIdx}>
              {/* Section label */}
              {row.label && (
                <SectionLabel label={row.label} color={row.divider} />
              )}

              {/* Node(s) */}
              {isParallel ? (
                <Box sx={{ display: 'flex', gap: 0.5 }}>
                  {row.nodes.map(nodeId => (
                    <Box key={nodeId} sx={{ flex: 1 }} ref={el => { nodeRefs.current[nodeId] = el; }}>
                      <NodeCard
                        agent={AGENTS[nodeId]}
                        status={nodeStatuses[nodeId] || 'pending'}
                        isSelected={selectedAgent?.id === nodeId}
                        onClick={setSelectedAgent}
                        compact
                      />
                    </Box>
                  ))}
                </Box>
              ) : (
                row.nodes.map(nodeId => (
                  <Box key={nodeId} ref={el => { nodeRefs.current[nodeId] = el; }}>
                    <NodeCard
                      agent={AGENTS[nodeId]}
                      status={nodeStatuses[nodeId] || 'pending'}
                      isSelected={selectedAgent?.id === nodeId}
                      onClick={setSelectedAgent}
                    />
                  </Box>
                ))
              )}

              {/* Connector to next row */}
              {!isLast && <Connector status={cs} slim={isParallel || FLOW_ROWS[rowIdx + 1]?.nodes.length > 1} />}
            </Box>
          );
        })}
      </Box>

      {/* ── Selected agent detail ── */}
      {selectedAgent && (
        <Box sx={{ borderTop: '1px solid #e8edf3', bgcolor: '#fafbfc', flexShrink: 0, px: 2, py: 1.25 }}>
          <Box sx={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', mb: 0.5 }}>
            <Box>
              <Typography sx={{ fontSize: '0.76rem', fontWeight: 700, color: '#0f172a' }}>{selectedAgent.label}</Typography>
              <Typography sx={{ fontSize: '0.62rem', color: '#94a3b8' }}>{selectedAgent.sublabel}</Typography>
            </Box>
            <IconButton size="small" onClick={() => setSelectedAgent(null)} sx={{ color: '#94a3b8', fontSize: '0.7rem' }}>✕</IconButton>
          </Box>
          <Typography sx={{ fontSize: '0.69rem', color: '#475569', lineHeight: 1.6, mb: 0.75 }}>
            {selectedAgent.id === 'trigger'      && 'Live KPI telemetry from 14 operator sites (r1–r14), streamed from the Zenodo dataset (DOI: 10.5281/zenodo.8147768). This is the equipment feedback loop into the ML tier.'}
            {selectedAgent.id === 'smart_manager'&& 'The AI tier (Gemini). Reads the operator\'s plain-language request and picks ONE high-level intent (save_energy / max_capacity / heal). Deliberately kept OUT of the real-time loop — it never issues a raw command, so control-loop hallucination stays 0%.'}
            {selectedAgent.id === 'anomaly'      && 'ML "SPOT a fault": an unsupervised Isolation Forest scores every KPI sample. Non-generative, so it cannot hallucinate. Drives Festival Mode (RQ2) congestion detection and Self-Healing (RQ3) fault detection.'}
            {selectedAgent.id === 'forecast'     && 'ML "PREDICT how busy soon": an LSTM forecasts near-future load (~1h ahead). Sets TRX sleep windows for Night Mode (RQ1) and pre-empts peaks for Festival Mode (RQ2).'}
            {selectedAgent.id === 'decision'     && 'The ML Local-Team child agent "DECIDE": turns the anomaly + forecast outputs into one structured, in-bounds action proposal. Real-time and deterministic — no LLM in this path.'}
            {selectedAgent.id === 'safety_gate'  && 'The symbolic half of the neurosymbolic design — deterministic rules, NOT AI. It boundary-checks every proposed action (sleep only if predicted load < 300/1000, power 0–100%, offload ≤ 80% neighbour capacity, mitigation-only during an active fault), giving a formal 0% false-pass guarantee — an architectural alternative to Habib et al.\'s learned, probabilistic safety classifier.'}
            {selectedAgent.id === 'action'       && 'Only Safety-Gate-approved commands reach the equipment: SetTRXPower (Night/RQ1), AdjustHandover / offload (Festival/RQ2), restart / reroute (Self-Healing/RQ3).'}
            {selectedAgent.id === 'result'       && 'Scenario outcome metrics, evaluated over 474 episodes: % kWh saved (RQ1) · Call Blocking Probability % (RQ2) · MTTD + MTTR in seconds (RQ3).'}
          </Typography>
          {selectedAgent.tools.length > 0 && (
            <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.4 }}>
              {selectedAgent.tools.map(t => (
                <Chip key={t} label={t} size="small" sx={{
                  height: 16, fontSize: '0.57rem', fontFamily: 'monospace',
                  bgcolor: '#f0f9ff', color: '#0284c7', border: '1px solid #bae6fd',
                }} />
              ))}
            </Box>
          )}
        </Box>
      )}

      {/* ── Run summary (real model output from the last question) ── */}
      {trace?.metrics && runState !== 'idle' && (
        <Box sx={{
          px: 1.5, py: 0.85, borderTop: '1px solid #e8edf3', bgcolor: '#fafbfc', flexShrink: 0,
          display: 'flex', flexWrap: 'wrap', gap: 0.5,
        }}>
          {[
            ['KPI', trace.metrics.kpi_sample],
            ['IF score', trace.metrics.anomaly_score],
            ['LSTM', trace.metrics.predicted_load],
            ['Action', trace.metrics.action],
            ['Gate', trace.metrics.gate_approved ? 'APPROVED' : 'BLOCKED'],
            ['Latency', trace.metrics.decision_latency_ms != null ? `${trace.metrics.decision_latency_ms} ms` : null],
          ].filter(([, v]) => v !== null && v !== undefined).map(([k, v]) => (
            <Chip
              key={k}
              label={`${k} ${v}`}
              size="small"
              sx={{
                height: 17, fontSize: '0.55rem', fontFamily: 'monospace', fontWeight: 600,
                bgcolor: k === 'Gate'
                  ? (trace.metrics.gate_approved ? '#f0fdf4' : '#fef2f2')
                  : '#ffffff',
                color: k === 'Gate'
                  ? (trace.metrics.gate_approved ? '#047857' : '#b91c1c')
                  : '#475569',
                border: `1px solid ${k === 'Gate'
                  ? (trace.metrics.gate_approved ? '#bbf7d0' : '#fecaca')
                  : '#e2e8f0'}`,
              }}
            />
          ))}
        </Box>
      )}

      {/* ── Communication Log ── */}
      <Box sx={{ borderTop: '1px solid #e8edf3', flexShrink: 0 }}>
        <Box
          onClick={() => setShowComms(p => !p)}
          sx={{
            px: 2, py: 0.7, display: 'flex', alignItems: 'center', gap: 1,
            cursor: 'pointer', bgcolor: '#f8fafc',
            '&:hover': { bgcolor: '#f1f5f9' },
          }}
        >
          <ChatIcon sx={{ fontSize: 12, color: '#94a3b8' }} />
          <Typography sx={{ fontSize: '0.67rem', fontWeight: 600, color: '#64748b', flex: 1 }}>
            Agent Communication Log {commLog.length > 0 && `(${commLog.length})`}
          </Typography>
          <ExpandMoreIcon sx={{
            fontSize: 14, color: '#94a3b8',
            transform: showComms ? 'rotate(180deg)' : 'none',
            transition: 'transform 0.2s',
          }} />
        </Box>

        {showComms && (
          <Box sx={{ maxHeight: 128, overflowY: 'auto', bgcolor: '#0f172a', px: 1.5, py: 1 }}>
            {commLog.length === 0 ? (
              <Typography sx={{ fontSize: '0.61rem', color: '#475569', fontFamily: 'monospace' }}>
                Ask the Smart Manager a question — the agents log every hop here.
              </Typography>
            ) : (
              commLog.map((entry, i) => (
                <Box key={entry.id} sx={{ mb: 0.5, animation: i === commLog.length - 1 ? 'node-entrance 0.3s ease' : 'none' }}>
                  <Box sx={{ display: 'flex', alignItems: 'flex-start', gap: 0.75 }}>
                    <Typography sx={{ fontSize: '0.56rem', color: '#475569', fontFamily: 'monospace', flexShrink: 0, mt: '1px' }}>
                      {entry.ts}
                    </Typography>
                    <Box sx={{ flex: 1, minWidth: 0 }}>
                      <Typography sx={{ fontSize: '0.61rem', fontFamily: 'monospace', lineHeight: 1.3 }}>
                        <Box component="span" sx={{ color: '#60a5fa', fontWeight: 700 }}>{entry.from}</Box>
                        {entry.to !== '—' && (
                          <>
                            <Box component="span" sx={{ color: '#475569' }}> → </Box>
                            <Box component="span" sx={{ color: '#a78bfa' }}>{entry.to}</Box>
                          </>
                        )}
                        <Box component="span" sx={{ color: '#94a3b8' }}>:</Box>
                      </Typography>
                      <Typography sx={{ fontSize: '0.61rem', fontFamily: 'monospace', color: '#e2e8f0', lineHeight: 1.4, wordBreak: 'break-word' }}>
                        {entry.msg}
                      </Typography>
                    </Box>
                  </Box>
                </Box>
              ))
            )}
            <div ref={commEndRef} />
          </Box>
        )}
      </Box>

      {/* ── Legend ── */}
      <Box sx={{
        px: 1.5, py: 0.6, borderTop: '1px solid #e8edf3', bgcolor: '#f8fafc',
        display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexShrink: 0,
      }}>
        <Box sx={{ display: 'flex', gap: 1.25 }}>
          {[['#e2e8f0','Pending'],['#2563eb','Active'],['#059669','Done'],['#dc2626','Failed']].map(([c, l]) => (
            <Box key={l} sx={{ display: 'flex', alignItems: 'center', gap: 0.4 }}>
              <Box sx={{ width: 6, height: 6, borderRadius: '50%', bgcolor: c }} />
              <Typography sx={{ fontSize: '0.57rem', color: '#94a3b8', fontWeight: 500 }}>{l}</Typography>
            </Box>
          ))}
        </Box>
        <Typography sx={{ fontSize: '0.56rem', color: '#cbd5e1' }}>Tap for details</Typography>
      </Box>
    </Paper>
  );
}
