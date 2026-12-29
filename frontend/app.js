/* T20 Score Projection Studio - Vanilla JS + Crisp SVG Analytics */

const MODEL_META = {
  ensemble: { label: "Weighted Ensemble", color: "#10b981" },
  gradient_boosting: { label: "Gradient Boosting", color: "#34d399" },
  random_forest: { label: "Random Forest", color: "#38bdf8" },
  ridge: { label: "Ridge Regression", color: "#a78bfa" },
  crr_baseline: { label: "CRR Baseline", color: "#f59e0b" },
};

const FEATURE_LABELS = {
  balls_bowled: "Balls Bowled",
  balls_remaining: "Balls Remaining",
  wickets_lost: "Wickets Lost",
  wickets_in_hand: "Wickets in Hand",
  current_score: "Current Score",
  current_run_rate: "Current Run Rate",
  runs_last_30: "Recent Runs (Last 5 ov)",
  recent_run_rate: "Recent Run Rate",
  wickets_last_30: "Recent Wickets (5 ov)",
  momentum_delta: "Momentum Delta (RRR-CRR)",
  resource_remaining: "DLS Resource %",
  weighted_remaining_capacity: "Weighted Capacity",
  phase_powerplay: "Powerplay Phase",
  phase_middle: "Middle Phase",
  phase_death: "Death Phase",
  batting_strength: "Batting Rating",
  bowling_strength: "Bowling Rating",
  matchup_edge: "Matchup Edge",
  venue_par: "Venue Par Score",
  pitch_score_delta: "Pitch Run Delta",
  pitch_wicket_mult: "Pitch Wicket Factor",
  dew_second_innings: "Dew × 2nd Innings",
  is_chasing: "Chasing Flag",
  required_run_rate_gap: "Req. RR Gap",
  crr_projection_remaining: "CRR Rem. Projection",
};

const state = {
  metadata: null,
  metrics: null,
  sampleMatches: [],
  innings: 1,
  pinned: [],
  lastPrediction: null,
  debounceTimer: null,
};

const $ = (id) => document.getElementById(id);

function ballsToOversStr(balls) {
  const b = Math.max(0, Math.min(120, Math.round(balls)));
  return `${Math.floor(b / 6)}.${b % 6}`;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function setStatus(ok, text) {
  const pill = $("api-status");
  pill.classList.toggle("error", !ok);
  $("api-status-text").textContent = text;
}

/* ---------- API helpers ---------- */
async function apiGet(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path} returned ${res.status}`);
  return res.json();
}

async function apiPost(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path} returned ${res.status}`);
  return res.json();
}

/* ---------- Initialization ---------- */
async function init() {
  bindTabs();
  bindControls();

  try {
    const [meta, metrics, samples] = await Promise.all([
      apiGet("/api/metadata"),
      apiGet("/api/metrics"),
      apiGet("/api/sample-matches"),
    ]);
    state.metadata = meta;
    state.metrics = metrics;
    state.sampleMatches = samples.matches || [];

    populateSelects(meta);
    renderMetricsView(metrics);
    populateReplayMatches(state.sampleMatches);
    setStatus(true, "Model Ready");
    await requestPrediction();
  } catch (err) {
    console.error("Failed to initialize:", err);
    setStatus(false, "API Offline");
  }
}

function populateSelects(meta) {
  const teams = Object.keys(meta.teams);
  const batSel = $("select-batting");
  const bowlSel = $("select-bowling");
  batSel.innerHTML = teams
    .map((t) => `<option value="${escapeHtml(t)}">${escapeHtml(t)} (${meta.teams[t].code})</option>`)
    .join("");
  bowlSel.innerHTML = teams
    .map((t) => `<option value="${escapeHtml(t)}">${escapeHtml(t)} (${meta.teams[t].code})</option>`)
    .join("");
  batSel.value = "India";
  bowlSel.value = "Australia";

  const venueSel = $("select-venue");
  venueSel.innerHTML = Object.entries(meta.venues)
    .map(
      ([v, info]) =>
        `<option value="${escapeHtml(v)}">${escapeHtml(v)} (Par ${info.par_score})</option>`
    )
    .join("");
  venueSel.value = "Wankhede Stadium, Mumbai";

  const pitchSel = $("select-pitch");
  pitchSel.innerHTML = Object.entries(meta.pitch_types)
    .map(([p, info]) => {
      const sign = info.score_delta >= 0 ? `+${info.score_delta}` : `${info.score_delta}`;
      return `<option value="${escapeHtml(p)}">${escapeHtml(p)} (${sign}r)</option>`;
    })
    .join("");
  pitchSel.value = "Balanced";
}

function bindTabs() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".nav-tab").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".view").forEach((v) => {
        v.classList.toggle("active", v.id === `view-${target}`);
      });
    });
  });
}

function bindControls() {
  $("btn-inn-1").addEventListener("click", () => setInnings(1));
  $("btn-inn-2").addEventListener("click", () => setInnings(2));

  $("toggle-dew").addEventListener("change", () => {
    $("dew-label").textContent = $("toggle-dew").checked ? "On" : "Off";
    schedulePrediction();
  });

  $("input-wickets").addEventListener("input", () => {
    $("wickets-val").textContent = $("input-wickets").value;
    const maxL30 = Number($("input-wickets").value);
    if (Number($("input-last30-wkts").value) > maxL30) {
      $("input-last30-wkts").value = String(maxL30);
    }
    schedulePrediction();
  });

  $("input-balls").addEventListener("input", () => {
    const balls = Number($("input-balls").value);
    $("overs-display").textContent = `${ballsToOversStr(balls)} ov (${balls} balls)`;
    schedulePrediction();
  });

  [
    "select-batting",
    "select-bowling",
    "select-venue",
    "select-pitch",
    "input-score",
    "input-target",
    "input-last30-runs",
    "input-last30-wkts",
    "select-model",
  ].forEach((id) => {
    $(id).addEventListener("input", schedulePrediction);
    $(id).addEventListener("change", schedulePrediction);
  });

  // Reset
  $("btn-reset").addEventListener("click", () => {
    setInnings(1, true);
    $("select-batting").value = "India";
    $("select-bowling").value = "Australia";
    $("select-venue").value = "Wankhede Stadium, Mumbai";
    $("select-pitch").value = "Balanced";
    $("toggle-dew").checked = false;
    $("dew-label").textContent = "Off";
    $("input-score").value = "98";
    $("input-wickets").value = "3";
    $("wickets-val").textContent = "3";
    $("input-balls").value = "66";
    $("overs-display").textContent = "11.0 ov (66 balls)";
    $("input-last30-runs").value = "44";
    $("input-last30-wkts").value = "1";
    $("input-target").value = "182";
    $("select-model").value = "ensemble";
    requestPrediction();
  });

  // What-If actions
  $("btn-sim-wkt").addEventListener("click", () => {
    const w = Math.min(9, Number($("input-wickets").value) + 1);
    const lw = Math.min(w, Number($("input-last30-wkts").value) + 1);
    $("input-wickets").value = String(w);
    $("wickets-val").textContent = String(w);
    $("input-last30-wkts").value = String(lw);
    requestPrediction();
  });

  $("btn-sim-over").addEventListener("click", () => {
    const b = Math.min(119, Number($("input-balls").value) + 6);
    const s = Number($("input-score").value) + 9;
    const lr = Math.min(s, Number($("input-last30-runs").value) + 3);
    $("input-balls").value = String(b);
    $("overs-display").textContent = `${ballsToOversStr(b)} ov (${b} balls)`;
    $("input-score").value = String(s);
    $("input-last30-runs").value = String(lr);
    requestPrediction();
  });

  $("btn-sim-surge").addEventListener("click", () => {
    const b = Math.min(119, Number($("input-balls").value) + 6);
    const s = Number($("input-score").value) + 18;
    const lr = Math.min(s, Number($("input-last30-runs").value) + 10);
    $("input-balls").value = String(b);
    $("overs-display").textContent = `${ballsToOversStr(b)} ov (${b} balls)`;
    $("input-score").value = String(s);
    $("input-last30-runs").value = String(lr);
    requestPrediction();
  });

  $("btn-save-scenario").addEventListener("click", () => {
    if (!state.lastPrediction) return;
    const ctx = state.lastPrediction.match_context;
    state.pinned.unshift({
      title: `${ctx.batting_team} ${ctx.current_score}/${ctx.wickets_lost} (${ctx.overs_str})`,
      sub: `${ctx.venue.split(",")[0]} · ${ctx.pitch_type}${ctx.innings === 2 ? ` · Target ${ctx.target}` : ""}`,
      model: MODEL_META[state.lastPrediction.selected_model]?.label || state.lastPrediction.selected_model,
      projected: state.lastPrediction.projected_score,
      range: `${state.lastPrediction.interval_80[0]}–${state.lastPrediction.interval_80[1]}`,
    });
    state.pinned = state.pinned.slice(0, 6);
    renderPinned();
  });

  $("btn-clear-scenarios").addEventListener("click", () => {
    state.pinned = [];
    renderPinned();
  });

  $("select-sample-match").addEventListener("change", (e) => {
    const match = state.sampleMatches.find((m) => m.id === e.target.value);
    if (match) renderReplay(match);
  });
}

function setInnings(inn, silent = false) {
  state.innings = inn;
  $("btn-inn-1").classList.toggle("active", inn === 1);
  $("btn-inn-2").classList.toggle("active", inn === 2);
  $("target-group").classList.toggle("hidden", inn === 1);
  $("winprob-card").classList.toggle("hidden", inn === 1);
  if (!silent) requestPrediction();
}

function schedulePrediction() {
  clearTimeout(state.debounceTimer);
  state.debounceTimer = setTimeout(requestPrediction, 90);
}

function readPayload() {
  const score = Math.max(0, Number($("input-score").value) || 0);
  const wickets = Math.max(0, Math.min(9, Number($("input-wickets").value) || 0));
  const balls = Math.max(0, Math.min(119, Number($("input-balls").value) || 0));
  return {
    innings: state.innings,
    target: state.innings === 2 ? Math.max(1, Number($("input-target").value) || 180) : 0,
    batting_team: $("select-batting").value,
    bowling_team: $("select-bowling").value,
    venue: $("select-venue").value,
    pitch_type: $("select-pitch").value,
    dew: $("toggle-dew").checked,
    current_score: score,
    wickets_lost: wickets,
    balls_bowled: balls,
    runs_last_30: Math.min(score, Math.max(0, Number($("input-last30-runs").value) || 0)),
    wickets_last_30: Math.min(wickets, Math.max(0, Number($("input-last30-wkts").value) || 0)),
    model: $("select-model").value,
  };
}

async function requestPrediction() {
  try {
    const res = await apiPost("/api/predict", readPayload());
    state.lastPrediction = res;
    renderPrediction(res);
    setStatus(true, "Model Ready");
  } catch (err) {
    console.error("Prediction error:", err);
    setStatus(false, "Prediction Error");
  }
}

/* ---------- Render Predictor ---------- */
function renderPrediction(data) {
  const ctx = data.match_context;
  $("hero-projected").textContent = String(data.projected_score);
  $("hero-range-80").textContent = `${data.interval_80[0]} – ${data.interval_80[1]}`;
  $("hero-range-90").textContent = `${data.interval_90[0]} – ${data.interval_90[1]}`;
  $("hero-std").textContent = String(data.uncertainty_std);
  $("hero-subline").textContent =
    `+${Math.round(data.remaining_runs)} projected runs in ${ctx.balls_remaining} remaining balls · Adjusted par ${ctx.adjusted_par}`;

  const phaseBadge = $("badge-phase");
  phaseBadge.textContent = `${ctx.phase} Overs`;
  phaseBadge.classList.toggle("death", ctx.phase === "Death");

  const parDiff = ctx.runs_vs_par;
  const parBadge = $("badge-par");
  parBadge.textContent = `vs Par: ${parDiff >= 0 ? "+" : ""}${Math.round(parDiff)}`;
  parBadge.classList.toggle("behind", parDiff < -3);

  $("badge-model").textContent = MODEL_META[data.selected_model]?.label || data.selected_model;

  // KPI strip
  $("kpi-crr").textContent = ctx.crr.toFixed(2);
  $("kpi-prr").textContent = ctx.projected_remaining_rr.toFixed(2);
  if (ctx.innings === 2 && ctx.rrr !== null) {
    $("kpi-slot3-label").textContent = "Required RR";
    $("kpi-slot3-val").textContent = ctx.rrr.toFixed(2);
  } else {
    $("kpi-slot3-label").textContent = "Death Overs (16-20)";
    $("kpi-slot3-val").textContent = `${ctx.projected_death_runs}r`;
  }
  $("kpi-res").textContent = `${ctx.resource_remaining_pct.toFixed(1)}%`;
  const wImp = ctx.plus_one_wicket_impact;
  $("kpi-wkt-impact").textContent = `${wImp > 0 ? "+" : ""}${wImp.toFixed(1)}r`;

  // Win probability bar for 2nd innings
  if (ctx.innings === 2 && ctx.win_probability_batting !== null) {
    $("winprob-card").classList.remove("hidden");
    const pct = ctx.win_probability_batting;
    $("winprob-team").textContent = `${ctx.batting_team} Win Probability`;
    $("winprob-pct").textContent = `${pct.toFixed(1)}%`;
    $("winprob-bar").style.width = `${Math.max(2, Math.min(100, pct))}%`;
    const need = Math.max(0, ctx.target - ctx.current_score);
    $("winprob-sub").textContent =
      need === 0
        ? "Target achieved!"
        : `Need ${need} runs from ${ctx.balls_remaining} balls · Projected margin: ${
            data.projected_score >= ctx.target ? "+" : ""
          }${data.projected_score - ctx.target}`;
  } else {
    $("winprob-card").classList.add("hidden");
  }

  renderTrajectoryChart(data);
  renderModelComparison(data);
}

function renderTrajectoryChart(data) {
  const wrap = $("trajectory-chart");
  const pts = data.trajectory;
  if (!pts || pts.length === 0) return;

  const W = 820;
  const H = 300;
  const pad = { l: 46, r: 22, t: 22, b: 36 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const target = data.match_context.innings === 2 ? data.match_context.target : 0;
  const maxVal = Math.max(
    180,
    target + 12,
    ...pts.map((p) => Math.max(p.high || 0, p.bull || 0, p.par || 0, p.projected || 0))
  );
  const yMax = Math.ceil(maxVal / 20) * 20;

  const sx = (ov) => pad.l + (ov / 20) * plotW;
  const sy = (val) => pad.t + plotH - (val / yMax) * plotH;

  // Grid lines
  let grid = "";
  const yTicks = 5;
  for (let i = 0; i <= yTicks; i++) {
    const val = Math.round((yMax / yTicks) * i);
    const y = sy(val);
    grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#1c303b" stroke-width="1" />`;
    grid += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#6f8b9b">${val}</text>`;
  }
  for (const ov of [0, 6, 10, 15, 20]) {
    const x = sx(ov);
    grid += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H - pad.b}" stroke="#1a2c36" stroke-dasharray="3,4" />`;
    grid += `<text x="${x}" y="${H - 12}" text-anchor="middle" font-size="11" fill="#6f8b9b">${ov} ov</text>`;
  }

  // Phase background shading
  const phaseBg = `
    <rect x="${sx(0)}" y="${pad.t}" width="${sx(6) - sx(0)}" height="${plotH}" fill="rgba(56,189,248,0.035)" />
    <rect x="${sx(15)}" y="${pad.t}" width="${sx(20) - sx(15)}" height="${plotH}" fill="rgba(245,158,11,0.045)" />
    <text x="${(sx(0) + sx(6)) / 2}" y="${pad.t + 14}" text-anchor="middle" font-size="10" fill="#5b7a8c">POWERPLAY</text>
    <text x="${(sx(6) + sx(15)) / 2}" y="${pad.t + 14}" text-anchor="middle" font-size="10" fill="#5b7a8c">MIDDLE</text>
    <text x="${(sx(15) + sx(20)) / 2}" y="${pad.t + 14}" text-anchor="middle" font-size="10" fill="#9a7d4a">DEATH</text>
  `;

  const pastPts = pts.filter((p) => !p.is_future);
  const futPts = pts.filter((p) => p.is_current || p.is_future);

  const linePath = (arr, key) =>
    arr.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.over).toFixed(1)},${sy(p[key]).toFixed(1)}`).join(" ");

  // 80% confidence ribbon
  let ribbon = "";
  if (futPts.length > 1) {
    const top = futPts.map((p) => `${sx(p.over).toFixed(1)},${sy(p.high).toFixed(1)}`).join(" L");
    const bot = [...futPts].reverse().map((p) => `${sx(p.over).toFixed(1)},${sy(p.low).toFixed(1)}`).join(" L");
    ribbon = `<path d="M${top} L${bot} Z" fill="rgba(16,185,129,0.16)" stroke="none" />`;
  }

  // Target line for chase
  let targetLine = "";
  if (target > 0) {
    const ty = sy(target);
    targetLine = `
      <line x1="${pad.l}" y1="${ty}" x2="${W - pad.r}" y2="${ty}" stroke="#f43f5e" stroke-width="1.6" stroke-dasharray="6,4" />
      <text x="${pad.l + 8}" y="${Math.max(pad.t + 12, ty - 6)}" font-size="11" font-weight="700" fill="#fb7185">Target ${target}</text>
    `;
  }

  const curPt = pts.find((p) => p.is_current);
  const endPt = futPts[futPts.length - 1];

  const curMarker = curPt
    ? `
      <line x1="${sx(curPt.over)}" y1="${pad.t}" x2="${sx(curPt.over)}" y2="${H - pad.b}" stroke="rgba(255,255,255,0.22)" stroke-dasharray="3,3" />
      <circle cx="${sx(curPt.over)}" cy="${sy(curPt.projected)}" r="5.5" fill="#ffffff" stroke="#081116" stroke-width="2" />
      <text x="${sx(curPt.over)}" y="${Math.max(pad.t + 26, sy(curPt.projected) - 10)}" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">${Math.round(curPt.projected)}/${data.match_context.wickets_lost}</text>
    `
    : "";

  const endMarker = endPt && endPt.over > (curPt?.over || 0)
    ? `
      <circle cx="${sx(endPt.over)}" cy="${sy(endPt.projected)}" r="5.5" fill="#34d399" stroke="#042018" stroke-width="2" />
      <text x="${sx(endPt.over) - 6}" y="${Math.max(pad.t + 14, sy(endPt.projected) - 11)}" text-anchor="end" font-size="12" font-weight="800" fill="#34d399">${data.projected_score}</text>
    `
    : "";

  wrap.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Over-by-over T20 projected score trajectory">
      ${phaseBg}
      ${grid}
      ${ribbon}
      <path d="${linePath(pts, "par")}" fill="none" stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="4,4" opacity="0.85" />
      ${futPts.length > 1 ? `<path d="${linePath(futPts, "bear")}" fill="none" stroke="#f59e0b" stroke-width="1.6" stroke-dasharray="3,3" opacity="0.9" />` : ""}
      ${pastPts.length > 1 ? `<path d="${linePath(pastPts, "projected")}" fill="none" stroke="#ffffff" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" />` : ""}
      ${futPts.length > 1 ? `<path d="${linePath(futPts, "projected")}" fill="none" stroke="#34d399" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />` : ""}
      ${targetLine}
      ${curMarker}
      ${endMarker}
    </svg>
  `;
}

function renderModelComparison(data) {
  const container = $("model-comparison-bars");
  const models = data.models;
  const order = ["ensemble", "gradient_boosting", "random_forest", "ridge", "crr_baseline"];
  const maxVal = Math.max(200, ...Object.values(models));
  const minVal = Math.max(0, Math.min(...Object.values(models)) - 35);

  container.innerHTML = order
    .map((key) => {
      const val = models[key];
      const meta = MODEL_META[key];
      const pct = Math.max(12, Math.min(100, ((val - minVal) / (maxVal - minVal || 1)) * 100));
      const isSelected = key === data.selected_model;
      return `
        <div class="mbar-row ${isSelected ? "selected" : ""}">
          <span class="mbar-name">${meta.label}</span>
          <div class="mbar-track">
            <div class="mbar-fill" style="width:${pct.toFixed(1)}%; background:${meta.color};"></div>
          </div>
          <span class="mbar-val tabular">${Math.round(val)}</span>
        </div>
      `;
    })
    .join("");
}

function renderPinned() {
  const el = $("scenarios-list");
  if (state.pinned.length === 0) {
    el.className = "scenarios-empty";
    el.textContent =
      "Pin snapshots while tweaking overs, wickets, or pitch conditions to compare projections side by side.";
    return;
  }
  el.className = "";
  el.innerHTML = state.pinned
    .map(
      (s) => `
      <div class="scenario-item">
        <div>
          <div class="scenario-title">${escapeHtml(s.title)}</div>
          <div class="scenario-sub">${escapeHtml(s.sub)} · ${escapeHtml(s.model)} · 80%: ${s.range}</div>
        </div>
        <div class="scenario-proj tabular">${s.projected}</div>
      </div>`
    )
    .join("");
}

/* ---------- Render Model Evaluation ---------- */
function renderMetricsView(metrics) {
  const ds = metrics.dataset;
  $("dataset-badges").innerHTML = `
    <span class="d-badge">Matches <strong>${ds.total_matches}</strong> (${ds.train_matches}/${ds.test_matches})</span>
    <span class="d-badge">Snapshots <strong>${ds.total_snapshots.toLocaleString()}</strong></span>
    <span class="d-badge">Features <strong>${ds.num_features}</strong></span>
    <span class="d-badge">Avg Score <strong>${ds.avg_final_score}</strong></span>
  `;
  $("training-meta").textContent = `Trained ${metrics.trained_at} in ${metrics.training_seconds}s · Range ${ds.min_final_score}–${ds.max_final_score}`;

  const order = ["ensemble", "gradient_boosting", "random_forest", "ridge", "crr_baseline"];
  const tbody = $("metrics-table").querySelector("tbody");
  tbody.innerHTML = order
    .map((key) => {
      const m = metrics.models[key];
      const w = metrics.ensemble_weights[key];
      const weightText = w !== undefined ? `${(w * 100).toFixed(1)}%` : "—";
      const isBest = key === "ensemble";
      return `
        <tr class="${isBest ? "best-row" : ""}">
          <td>${escapeHtml(m.label)}</td>
          <td class="tabular">${m.mae.toFixed(2)}</td>
          <td class="tabular">${m.rmse.toFixed(2)}</td>
          <td class="tabular">${m.r2.toFixed(4)}</td>
          <td class="tabular">${m.within_10.toFixed(1)}%</td>
          <td class="tabular">${m.within_15.toFixed(1)}%</td>
          <td class="tabular">${m.bias >= 0 ? "+" : ""}${m.bias.toFixed(2)}</td>
          <td class="tabular">${weightText}</td>
        </tr>
      `;
    })
    .join("");

  renderPhaseChart(metrics.phase_breakdown);
  renderScatterChart(metrics.scatter_points);
  renderImportanceList(metrics.feature_importances);
  renderGbrCurve(metrics.gbr_training_curve);
}

function renderPhaseChart(breakdown) {
  const wrap = $("phase-chart");
  const W = 560;
  const H = 240;
  const pad = { l: 42, r: 16, t: 28, b: 36 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const phases = ["Powerplay", "Middle", "Death"];
  const models = ["ensemble", "gradient_boosting", "random_forest", "ridge", "crr_baseline"];
  const maxMae = Math.max(
    18,
    ...phases.flatMap((ph) => models.map((m) => breakdown[m]?.[ph]?.mae || 0))
  );
  const yMax = Math.ceil(maxMae / 5) * 5;
  const sy = (v) => pad.t + plotH - (v / yMax) * plotH;

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const v = Math.round((yMax / 4) * i);
    const y = sy(v);
    grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#1c303b" />`;
    grid += `<text x="${pad.l - 7}" y="${y + 4}" text-anchor="end" font-size="10" fill="#6f8b9b">${v}</text>`;
  }

  let bars = "";
  const groupW = plotW / phases.length;
  const barW = Math.min(22, (groupW - 28) / models.length);

  phases.forEach((ph, pi) => {
    const gx = pad.l + pi * groupW + (groupW - barW * models.length) / 2;
    models.forEach((m, mi) => {
      const val = breakdown[m][ph].mae;
      const x = gx + mi * barW;
      const y = sy(val);
      const h = pad.t + plotH - y;
      bars += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(barW - 2).toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${MODEL_META[m].color}" opacity="0.9">
        <title>${ph} · ${MODEL_META[m].label}: MAE ${val}</title>
      </rect>`;
    });
    bars += `<text x="${(pad.l + pi * groupW + groupW / 2).toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="11" fill="#8ca4b3">${ph}</text>`;
  });

  const legend = models
    .map(
      (m, idx) =>
        `<rect x="${pad.l + idx * 102}" y="6" width="8" height="8" rx="2" fill="${MODEL_META[m].color}" />
         <text x="${pad.l + idx * 102 + 12}" y="14" font-size="10" fill="#8ca4b3">${m === "gradient_boosting" ? "GBR" : m === "random_forest" ? "RF" : m === "crr_baseline" ? "CRR" : m === "ridge" ? "Ridge" : "Ensemble"}</text>`
    )
    .join("");

  wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${legend}${grid}${bars}</svg>`;
}

function renderScatterChart(points) {
  const wrap = $("scatter-chart");
  const W = 560;
  const H = 240;
  const pad = { l: 44, r: 16, t: 18, b: 36 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const vals = points.flatMap((p) => [p.actual, p.predicted]);
  const lo = Math.floor(Math.min(...vals) / 20) * 20;
  const hi = Math.ceil(Math.max(...vals) / 20) * 20;
  const sx = (v) => pad.l + ((v - lo) / (hi - lo || 1)) * plotW;
  const sy = (v) => pad.t + plotH - ((v - lo) / (hi - lo || 1)) * plotH;

  let grid = "";
  const steps = 4;
  for (let i = 0; i <= steps; i++) {
    const v = Math.round(lo + ((hi - lo) / steps) * i);
    grid += `<line x1="${pad.l}" y1="${sy(v)}" x2="${W - pad.r}" y2="${sy(v)}" stroke="#1c303b" />`;
    grid += `<text x="${pad.l - 7}" y="${sy(v) + 4}" text-anchor="end" font-size="10" fill="#6f8b9b">${v}</text>`;
    grid += `<text x="${sx(v)}" y="${H - 12}" text-anchor="middle" font-size="10" fill="#6f8b9b">${v}</text>`;
  }

  const phaseColor = { Powerplay: "#38bdf8", Middle: "#10b981", Death: "#f59e0b" };
  const dots = points
    .map(
      (p) =>
        `<circle cx="${sx(p.actual).toFixed(1)}" cy="${sy(p.predicted).toFixed(1)}" r="3.2" fill="${phaseColor[p.phase] || "#34d399"}" opacity="0.68">
          <title>${p.phase} (ov ${p.over}): Actual ${p.actual}, Pred ${p.predicted}</title>
        </circle>`
    )
    .join("");

  wrap.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      ${grid}
      <line x1="${sx(lo)}" y1="${sy(lo)}" x2="${sx(hi)}" y2="${sy(hi)}" stroke="#ffffff" stroke-width="1.4" stroke-dasharray="5,4" opacity="0.45" />
      ${dots}
      <text x="${W - pad.r}" y="${H - 2}" text-anchor="end" font-size="10" fill="#6f8b9b">Actual →</text>
      <text x="${pad.l + 4}" y="${pad.t + 10}" font-size="10" fill="#6f8b9b">↑ Predicted</text>
    </svg>
  `;
}

function renderImportanceList(items) {
  const el = $("importance-list");
  const maxImp = items[0]?.importance || 1;
  el.innerHTML = items
    .slice(0, 10)
    .map((item) => {
      const label = FEATURE_LABELS[item.feature] || item.feature;
      const pct = (item.importance / maxImp) * 100;
      return `
        <div class="imp-row">
          <span class="imp-name" title="${escapeHtml(item.feature)}">${escapeHtml(label)}</span>
          <div class="imp-track"><div class="imp-fill" style="width:${pct.toFixed(1)}%"></div></div>
          <span class="imp-val tabular">${item.importance.toFixed(1)}%</span>
        </div>
      `;
    })
    .join("");
}

function renderGbrCurve(curve) {
  const wrap = $("gbr-curve-chart");
  if (!curve || curve.length === 0) return;
  const W = 560;
  const H = 240;
  const pad = { l: 44, r: 18, t: 18, b: 36 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const yMin = Math.floor(Math.min(...curve) - 2);
  const yMax = Math.ceil(Math.max(...curve) + 2);
  const sx = (i) => pad.l + (i / Math.max(1, curve.length - 1)) * plotW;
  const sy = (v) => pad.t + plotH - ((v - yMin) / (yMax - yMin || 1)) * plotH;

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const v = yMin + ((yMax - yMin) / 4) * i;
    const y = sy(v);
    grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#1c303b" />`;
    grid += `<text x="${pad.l - 7}" y="${y + 4}" text-anchor="end" font-size="10" fill="#6f8b9b">${v.toFixed(0)}</text>`;
  }

  const d = curve.map((v, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
  const area = `${d} L${sx(curve.length - 1).toFixed(1)},${(pad.t + plotH).toFixed(1)} L${sx(0).toFixed(1)},${(pad.t + plotH).toFixed(1)} Z`;

  wrap.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      ${grid}
      <path d="${area}" fill="rgba(52,211,153,0.12)" />
      <path d="${d}" fill="none" stroke="#34d399" stroke-width="2.5" stroke-linejoin="round" />
      <text x="${pad.l}" y="${H - 12}" font-size="10" fill="#6f8b9b">Tree 1</text>
      <text x="${W - pad.r}" y="${H - 12}" text-anchor="end" font-size="10" fill="#6f8b9b">Tree ${curve.length} (RMSE ${curve[curve.length - 1]})</text>
    </svg>
  `;
}

/* ---------- Render Match Replay ---------- */
function populateReplayMatches(matches) {
  const sel = $("select-sample-match");
  if (!matches.length) {
    sel.innerHTML = `<option>No sample matches</option>`;
    return;
  }
  sel.innerHTML = matches
    .map(
      (m) =>
        `<option value="${escapeHtml(m.id)}">${escapeHtml(m.batting_team)} vs ${escapeHtml(m.bowling_team)} · Inn ${m.innings} (Final ${m.actual_final_score})</option>`
    )
    .join("");
  renderReplay(matches[0]);
}

function renderReplay(match) {
  $("replay-summary").innerHTML = `
    <span class="d-badge">Match <strong>${escapeHtml(match.id)}</strong></span>
    <span class="d-badge">Venue <strong>${escapeHtml(match.venue)}</strong></span>
    <span class="d-badge">Pitch <strong>${escapeHtml(match.pitch_type)}</strong></span>
    <span class="d-badge">Actual Final <strong>${match.actual_final_score}</strong></span>
  `;

  const tl = match.timeline;
  const W = 1040;
  const H = 290;
  const pad = { l: 46, r: 22, t: 22, b: 36 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const allVals = [
    match.actual_final_score,
    ...tl.flatMap((t) => [t.pred_ensemble, t.pred_crr, t.score]),
  ];
  const lo = Math.max(0, Math.floor((Math.min(...allVals) - 10) / 20) * 20);
  const hi = Math.ceil((Math.max(...allVals) + 12) / 20) * 20;

  const sx = (ov) => pad.l + (ov / 20) * plotW;
  const sy = (v) => pad.t + plotH - ((v - lo) / (hi - lo || 1)) * plotH;

  let grid = "";
  for (let i = 0; i <= 5; i++) {
    const v = Math.round(lo + ((hi - lo) / 5) * i);
    grid += `<line x1="${pad.l}" y1="${sy(v)}" x2="${W - pad.r}" y2="${sy(v)}" stroke="#1c303b" />`;
    grid += `<text x="${pad.l - 8}" y="${sy(v) + 4}" text-anchor="end" font-size="11" fill="#6f8b9b">${v}</text>`;
  }
  for (let ov = 0; ov <= 20; ov += 2) {
    grid += `<text x="${sx(ov)}" y="${H - 12}" text-anchor="middle" font-size="11" fill="#6f8b9b">${ov}</text>`;
  }

  const pLine = (key) =>
    tl.map((t, i) => `${i === 0 ? "M" : "L"}${sx(t.over).toFixed(1)},${sy(t[key]).toFixed(1)}`).join(" ");

  const actualY = sy(match.actual_final_score);
  $("replay-chart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      ${grid}
      <line x1="${pad.l}" y1="${actualY}" x2="${W - pad.r}" y2="${actualY}" stroke="#ffffff" stroke-width="1.8" stroke-dasharray="6,4" opacity="0.7" />
      <text x="${W - pad.r - 4}" y="${Math.max(pad.t + 12, actualY - 6)}" text-anchor="end" font-size="11" font-weight="700" fill="#ffffff">Actual Final ${match.actual_final_score}</text>
      <path d="${pLine("pred_crr")}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="4,3" opacity="0.85" />
      <path d="${pLine("pred_ridge")}" fill="none" stroke="#a78bfa" stroke-width="1.6" opacity="0.7" />
      <path d="${pLine("pred_ensemble")}" fill="none" stroke="#34d399" stroke-width="3" stroke-linejoin="round" />
      ${tl.map((t) => `<circle cx="${sx(t.over).toFixed(1)}" cy="${sy(t.pred_ensemble).toFixed(1)}" r="3.4" fill="#34d399" />`).join("")}
    </svg>
  `;

  const tbody = $("replay-table").querySelector("tbody");
  tbody.innerHTML = tl
    .map((t) => {
      const err = t.pred_ensemble - match.actual_final_score;
      return `
        <tr>
          <td class="tabular">${t.over}.0</td>
          <td class="tabular"><strong>${t.score}/${t.wickets}</strong></td>
          <td class="tabular" style="color:#34d399;font-weight:700">${t.pred_ensemble.toFixed(1)}</td>
          <td class="tabular">${t.pred_gbr.toFixed(1)}</td>
          <td class="tabular">${t.pred_rf.toFixed(1)}</td>
          <td class="tabular">${t.pred_ridge.toFixed(1)}</td>
          <td class="tabular">${t.pred_crr.toFixed(1)}</td>
          <td class="tabular">${err >= 0 ? "+" : ""}${err.toFixed(1)}</td>
        </tr>
      `;
    })
    .join("");
}

document.addEventListener("DOMContentLoaded", init);
