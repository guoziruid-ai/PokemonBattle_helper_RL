/* Gen 9 VGC RL Live Analyzer & Team Simulation Workbench Frontend */

const state = {
  lang: "bilingual",
  teams: [],
  activeTeamId: null,
  editorSlots: [],
  simSessionId: null,
  simData: null,
  selectedA0: null,
  selectedA1: null,
  liveData: null,
  speciesCache: {},
};

const STAT_KEYS = ["hp", "atk", "def", "spa", "spd", "spe"];
const STAT_LABELS = {
  hp: { zh: "HP", en: "HP" },
  atk: { zh: "攻击", en: "Atk" },
  def: { zh: "防御", en: "Def" },
  spa: { zh: "特攻", en: "SpA" },
  spd: { zh: "特防", en: "SpD" },
  spe: { zh: "速度", en: "Spe" },
};

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

function fmtPair(zh, en) {
  if (state.lang === "zh") return zh || en || "";
  if (state.lang === "en") return en || zh || "";
  if (!zh || zh === en) return en || "";
  return `${zh} (${en})`;
}

function hpColor(frac) {
  if (frac > 0.5) return "#22c55e";
  if (frac > 0.25) return "#eab308";
  return "#ef4444";
}

function heatBg(val) {
  const v = Math.max(-1, Math.min(1, val));
  if (v >= 0) {
    const g = Math.round(60 + v * 120);
    return `rgba(22, ${g}, 74, ${0.35 + v * 0.55})`;
  }
  const r = Math.round(120 + (-v) * 110);
  return `rgba(${r}, 38, 38, ${0.35 + (-v) * 0.55})`;
}

// --- Tabs & Global Controls ---
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

document.getElementById("global-lang").addEventListener("change", (e) => {
  state.lang = e.target.value;
  populateTeamSelects();
  renderTeamList();
  renderEditorSlots();
  if (state.simData) renderSimState(state.simData);
  if (state.liveData) renderLiveSnapshot(state.liveData);
});

// --- Status & Catalog Bootstrap ---
async function refreshStatus() {
  try {
    const st = await api("/api/status");
    const gpuEl = document.getElementById("status-gpu");
    gpuEl.textContent = `Device: ${st.device.toUpperCase()} | ${st.checkpoint ? st.checkpoint.split(/[\\/]/).pop() : "Untrained"}`;
    gpuEl.className = "pill ok";
    const sdEl = document.getElementById("status-sd");
    sdEl.textContent = st.showdown_online ? `Showdown :${st.showdown_port} 在线` : `Showdown :${st.showdown_port} 离线`;
    sdEl.className = st.showdown_online ? "pill ok" : "pill warn";
  } catch (_e) {}
}

async function loadDatalists() {
  for (const cat of ["types", "natures", "items", "abilities", "species", "moves"]) {
    try {
      const limit = cat === "types" || cat === "natures" ? 50 : 100;
      const res = await api(`/api/catalog/${cat}?limit=${limit}`);
      const dl = document.getElementById(`dl-${cat}`);
      dl.innerHTML = res.items.map((it) => `<option value="${it.en}">${it.zh} (${it.en})</option>`).join("");
    } catch (_e) {}
  }
}

async function refreshTeams() {
  const res = await api("/api/teams");
  state.teams = res.teams;
  populateTeamSelects();
  renderTeamList();
  if (!state.editorSlots.length && state.teams.length) {
    loadTeamIntoEditor(state.teams[0].team_id);
  }
}

function populateTeamSelects() {
  const s1 = document.getElementById("sim-p1-team");
  const s2 = document.getElementById("sim-p2-team");
  const prev1 = s1.value;
  const prev2 = s2.value;
  const opts = state.teams
    .map((t) => `<option value="${t.team_id}">${t.is_custom ? "[自定义] " : ""}${fmtPair(t.name_zh, t.name_en)}</option>`)
    .join("");
  s1.innerHTML = opts;
  s2.innerHTML = opts;
  if (prev1 && state.teams.some((t) => t.team_id === prev1)) s1.value = prev1;
  if (prev2 && state.teams.some((t) => t.team_id === prev2)) s2.value = prev2;
  else if (state.teams.length > 1) s2.value = state.teams[1].team_id;
}

// --- Shared Visual Board, Recommendations & Heatmap Renderers ---
function renderBoardHtml(analysis) {
  const board = analysis.board;
  if (!board) return "";
  if (board.teampreview) {
    const mkSide = (mons, title, isOpp) => `
      <div class="mon-card ${isOpp ? "opp" : ""}" style="border-left-width:4px;">
        <div class="mon-head"><span>${title}</span></div>
        ${mons.map((m, i) => `
          <div style="padding:4px 0;border-bottom:1px solid #334155;">
            <b>${m.selected_in_teampreview ? "★ " : ""}${i + 1}. ${fmtPair(m.species_zh, m.species)}</b>
            ${m.tera_type ? `<span class="tag-chip">Tera:${fmtPair(m.tera_type_zh, m.tera_type)}</span>` : ""}
            <div class="mon-meta">${(state.lang === "en" ? m.moves : (m.moves_zh?.length ? m.moves_zh : m.moves)).join(" · ") || "未知"}</div>
          </div>
        `).join("")}
      </div>
    `;
    return `<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
      ${mkSide(board.my_team, "己方 6 只选出阵容 (P1)", false)}
      ${mkSide(board.opp_team, "对手 6 只 OTS 阵容 (P2)", true)}
    </div>`;
  }

  const mkMon = (m, slotLbl, isOpp) => {
    if (!m) return `<div class="mon-card ${isOpp ? "opp" : ""}"><div class="mon-meta">${slotLbl}: 空位</div></div>`;
    const pct = Math.round((m.fainted ? 0 : m.hp_fraction) * 100);
    const tera = m.tera_type ? `<span class="tag-chip" style="${m.is_terastallized ? "background:#7c3aed;color:#fff;" : ""}">${m.is_terastallized ? "太晶:" : "Tera:"}${fmtPair(m.tera_type_zh, m.tera_type)}</span>` : "";
    const boosts = Object.entries(m.boosts || {}).map(([k, v]) => `${k}${v > 0 ? "+" : ""}${v}`).join(" ");
    const item = m.item ? `@${fmtPair(m.item_zh, m.item)}` : "";
    const ab = m.ability ? fmtPair(m.ability_zh, m.ability) : "";
    return `
      <div class="mon-card ${isOpp ? "opp" : ""}">
        <div class="mon-head">
          <span>${slotLbl}: ${fmtPair(m.species_zh, m.species)} ${tera}</span>
          <span>${pct}%</span>
        </div>
        <div class="hp-track"><div class="hp-fill" style="width:${pct}%;background:${hpColor(pct / 100)};"></div></div>
        <div class="mon-meta">${(state.lang === "en" ? m.types : (m.types_zh || m.types)).join("/")} ${boosts ? `| ${boosts}` : ""} ${item ? `| ${item}` : ""} ${ab ? `| ${ab}` : ""}</div>
      </div>
    `;
  };

  const envPills = [
    ...(state.lang === "en" ? board.weather : (board.weather_zh || board.weather)),
    ...(state.lang === "en" ? board.fields : (board.fields_zh || board.fields)),
  ];
  const mySc = (state.lang === "en" ? board.my_side_conditions : (board.my_side_conditions_zh || board.my_side_conditions)).join(", ") || "无";
  const oppSc = (state.lang === "en" ? board.opp_side_conditions : (board.opp_side_conditions_zh || board.opp_side_conditions)).join(", ") || "无";

  return `
    <div class="arena-grid">
      <div class="side-col">
        ${mkMon(board.my_active[0], "己方左位", false)}
        ${mkMon(board.my_active[1], "己方右位", false)}
      </div>
      <div class="field-center">
        <div><b>存活</b><br/>己 ${board.my_alive_count}/4 vs 敌 ${board.opp_alive_estimate}/4</div>
        <div><b>太晶</b><br/>己${board.my_used_tera ? "已交" : "可用"} | 敌${board.opp_used_tera ? "已交" : "可用"}</div>
        <div>${envPills.length ? envPills.map((p) => `<span class="tag-chip">${p}</span>`).join("") : `<span class="mon-meta">无天气/场地</span>`}</div>
        <div class="mon-meta">己侧: ${mySc}<br/>敌侧: ${oppSc}</div>
      </div>
      <div class="side-col">
        ${mkMon(board.opp_active[0], "对手左位", true)}
        ${mkMon(board.opp_active[1], "对手右位", true)}
      </div>
    </div>
  `;
}

function renderRecsHtml(analysis, clickable = false) {
  const recs = analysis.recommendations || [];
  if (!recs.length) return `<div style="color:var(--muted);">${analysis.finished ? "🏁 对局已结束" : "暂无候选推荐"}</div>`;
  return recs.map((r, i) => {
    const label = state.lang === "en"
      ? (r.short_label_en || r.description_en)
      : (state.lang === "zh" ? (r.short_label_zh || r.description_zh) : `${r.short_label_zh || r.short_label}<div class="mon-meta">${r.short_label_en || ""}</div>`);
    const badges = `
      ${r.is_best_ev ? '<span class="badge ev">最优EV</span>' : ""}
      ${r.is_chosen ? '<span class="badge pol">RL首选</span>' : ""}
      ${r.is_heuristic_best ? '<span class="badge heur">启发式</span>' : ""}
    `;
    const evCls = r.expected_outcome_score >= 0 ? "val-pos" : "val-neg";
    return `
      <div class="rec-item ${r.is_best_ev ? "best-ev" : ""}" ${clickable ? `data-rec-a0="${r.action[0]}" data-rec-a1="${r.action[1]}"` : ""}>
        <div><b>#${i + 1}</b> ${badges}<span>${label}</span></div>
        <div style="text-align:right;white-space:nowrap;">
          <div style="color:var(--cyan);font-weight:700;">${(r.policy_prob * 100).toFixed(1)}%</div>
          <div class="${evCls}">EV ${r.expected_outcome_score >= 0 ? "+" : ""}${r.expected_outcome_score.toFixed(2)}</div>
          <div class="mon-meta">下限 ${r.worst_case_score >= 0 ? "+" : ""}${r.worst_case_score.toFixed(2)}</div>
        </div>
      </div>
    `;
  }).join("");
}

function renderHeatmapHtml(analysis) {
  const recs = (analysis.recommendations || []).slice(0, 5);
  const opps = (analysis.opp_responses || []).slice(0, 3);
  if (!recs.length || !opps.length) return `<div style="color:var(--muted);">暂无推演收益矩阵</div>`;

  let html = `<table class="heatmap"><thead><tr><th>我方候选 \\ 对手应对</th>`;
  opps.forEach((o) => {
    const lbl = state.lang === "en" ? (o.short_label_en || o.short_label) : (o.short_label_zh || o.short_label);
    html += `<th>${lbl}<br/><span style="color:var(--cyan);">P=${Math.round(o.prob * 100)}%</span></th>`;
  });
  html += `</tr></thead><tbody>`;

  recs.forEach((r, idx) => {
    const byIdx = {};
    (r.outcomes_vs_opp || []).forEach((b) => { byIdx[b.opp_response_idx] = b; });
    html += `<tr><td style="text-align:left;font-weight:700;">${r.is_best_ev ? "◆ " : ""}#${idx + 1}</td>`;
    opps.forEach((_o, ci) => {
      const br = byIdx[ci];
      if (!br) { html += `<td>-</td>`; return; }
      const sum = state.lang === "en" ? (br.summary_en || br.summary) : (br.summary_zh || br.summary);
      html += `<td style="background:${heatBg(br.net_advantage)};"><b>${br.net_advantage >= 0 ? "+" : ""}${br.net_advantage.toFixed(2)}</b><br/><span style="font-size:10.5px;">${sum}</span></td>`;
    });
    html += `</tr>`;
  });
  html += `</tbody></table>`;
  return html;
}

function renderAuditHtml(analysis) {
  const aud = analysis.audit;
  if (!aud) return "";
  const notes = state.lang === "en" && aud.rationale_notes_en?.length ? aud.rationale_notes_en : (aud.rationale_notes || []);
  return `
    <div style="background:var(--card-2);border:1px solid var(--border);border-radius:7px;padding:8px 10px;font-size:12px;">
      <b>决策诊断:</b> <span class="tag-chip">${aud.tag}</span>
      <span class="mon-meta">Regret=${aud.regret_vs_best_ev.toFixed(2)} | Risk=${aud.risk_level} | 熵 H=${(analysis.joint_entropy || 0).toFixed(2)}</span>
      <ul style="margin:6px 0 0 16px;padding:0;color:#cbd5e1;">
        ${notes.map((n) => `<li>${n}</li>`).join("")}
      </ul>
    </div>
  `;
}

function renderWinCurveSvg(curve) {
  if (!curve || curve.length < 2) return "";
  const w = 460, h = 84, pad = 12;
  const pts = curve.map((c, i) => {
    const x = pad + (i / Math.max(1, curve.length - 1)) * (w - 2 * pad);
    const y = h - pad - (c.win_prob / 100) * (h - 2 * pad);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  return `
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:78px;background:var(--card-2);border:1px solid var(--border);border-radius:6px;">
      <line x1="${pad}" y1="${h / 2}" x2="${w - pad}" y2="${h / 2}" stroke="#475569" stroke-dasharray="4 3" />
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${pts}" />
    </svg>
  `;
}

// --- TAB 1: Interactive Human-vs-AI Simulation ---
function renderSimControls(analysis) {
  const box = document.getElementById("sim-controls-container");
  if (analysis.finished) {
    box.innerHTML = `<div style="padding:12px;text-align:center;font-weight:700;font-size:15px;color:${analysis.won ? "#4ade80" : "#f87171"};">
      ${analysis.won ? "🏆 胜利 (P1 WIN)!" : "💥 战败 (P2 WIN)"} — 可点击上方「导出本局 PDF/PNG 复盘」保存完整分析手册
    </div>`;
    return;
  }

  const legal = analysis.legal_actions || { slot0: [], slot1_given_0: {} };
  const s0List = legal.slot0 || [];
  if (!s0List.some((x) => x.action === state.selectedA0)) {
    state.selectedA0 = s0List.length ? s0List[0].action : 0;
  }
  const s1List = legal.slot1_given_0[String(state.selectedA0)] || [];
  if (!s1List.some((x) => x.action === state.selectedA1)) {
    state.selectedA1 = s1List.length ? s1List[0].action : 0;
  }

  const slot0Title = analysis.phase === "teampreview_leads" ? "选出首发 #1 (Lead 1)" : (analysis.phase === "teampreview_back" ? "选出后排 #1 (Back 1)" : "左位行动 (Slot 0)");
  const slot1Title = analysis.phase === "teampreview_leads" ? "选出首发 #2 (Lead 2)" : (analysis.phase === "teampreview_back" ? "选出后排 #2 (Back 2)" : "右位行动 (Slot 1 · 已自动排除冲突动作)");

  const mkBtns = (list, sel, attr) => list.map((o) => {
    const lbl = state.lang === "en" ? o.label_en : (state.lang === "zh" ? o.label_zh : `${o.label_zh}`);
    const cls = `act-btn ${o.action === sel ? "selected" : ""} ${o.is_tera ? "tera" : ""} ${o.is_switch ? "sw" : ""}`;
    return `<button class="${cls}" ${attr}="${o.action}">${lbl}</button>`;
  }).join("");

  box.innerHTML = `
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
      <button class="btn success sm" id="btn-adopt-ev">◆ 一键采纳最优推演 (Best EV)</button>
      <button class="btn primary sm" id="btn-adopt-pol">🤖 一键采纳 RL 首选</button>
      <button class="btn sm" id="btn-adopt-heur">🧭 一键采纳启发式</button>
    </div>
    <div class="slot-box">
      <div style="font-weight:700;color:var(--cyan);">${slot0Title}</div>
      <div class="action-list">${mkBtns(s0List, state.selectedA0, "data-a0")}</div>
    </div>
    <div class="slot-box">
      <div style="font-weight:700;color:var(--cyan);">${slot1Title}</div>
      <div class="action-list">${mkBtns(s1List, state.selectedA1, "data-a1")}</div>
    </div>
    <button id="btn-submit-turn" class="btn primary" style="width:100%;padding:9px;font-size:13.5px;">⚡ 执行已选组合动作</button>
  `;

  box.querySelectorAll("[data-a0]").forEach((b) => {
    b.addEventListener("click", () => {
      state.selectedA0 = Number(b.dataset.a0);
      renderSimControls(analysis);
    });
  });
  box.querySelectorAll("[data-a1]").forEach((b) => {
    b.addEventListener("click", () => {
      state.selectedA1 = Number(b.dataset.a1);
      renderSimControls(analysis);
    });
  });
  box.querySelector("#btn-submit-turn").addEventListener("click", () => sendHumanAction({ a0: state.selectedA0, a1: state.selectedA1 }));
  box.querySelector("#btn-adopt-ev").addEventListener("click", () => sendHumanAction({ use_recommended: "best_ev" }));
  box.querySelector("#btn-adopt-pol").addEventListener("click", () => sendHumanAction({ use_recommended: "policy" }));
  box.querySelector("#btn-adopt-heur").addEventListener("click", () => sendHumanAction({ use_recommended: "heuristic" }));
}

function renderSimState(data) {
  state.simData = data;
  const an = data.analysis;
  document.getElementById("sim-arena-title").textContent =
    `${fmtPair(data.p1_team.name_zh, data.p1_team.name_en)}  VS  ${fmtPair(data.p2_team.name_zh, data.p2_team.name_en)}`;
  document.getElementById("sim-phase-badge").textContent = `Turn ${an.turn} · ${an.phase}`;
  const wpEl = document.getElementById("sim-winprob-badge");
  wpEl.textContent = `胜率 ${(an.win_prob * 100).toFixed(1)}%`;
  wpEl.className = `pill ${an.win_prob >= 0.5 ? "ok" : "warn"}`;
  document.getElementById("btn-sim-export").style.display = "inline-block";

  document.getElementById("sim-board-container").innerHTML = renderBoardHtml(an);
  renderSimControls(an);
  document.getElementById("sim-wincurve-svg").innerHTML = renderWinCurveSvg(data.win_curve);

  const recsBox = document.getElementById("sim-recs-container");
  recsBox.innerHTML = renderRecsHtml(an, !an.finished);
  recsBox.querySelectorAll("[data-rec-a0]").forEach((el) => {
    el.addEventListener("click", () => {
      state.selectedA0 = Number(el.dataset.recA0);
      state.selectedA1 = Number(el.dataset.recA1);
      renderSimControls(an);
    });
  });

  document.getElementById("sim-heatmap-container").innerHTML = renderHeatmapHtml(an);
  document.getElementById("sim-audit-box").innerHTML = renderAuditHtml(an);

  const feed = data.turn_feed || [];
  document.getElementById("sim-turn-feed").innerHTML = feed.length
    ? [...feed].reverse().map((f) => `
      <div class="feed-item">
        <div><b>Step #${f.step} (T${f.turn})</b> <span class="tag-chip">${f.tag}</span>
          ${state.lang === "en" ? f.action_en : f.action_zh}
          <span class="mon-meta">(${Math.round(f.win_prob_before * 100)}% → ${Math.round(f.win_prob_after * 100)}%)</span>
        </div>
        <div class="mon-meta">${(state.lang === "en" ? f.events_en : f.events_zh).join(" · ")}</div>
      </div>
    `).join("")
    : "暂无已执行回合";
}

async function sendHumanAction(payload) {
  if (!state.simSessionId) return;
  try {
    const nextState = await api(`/api/sim/${state.simSessionId}/act`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.selectedA0 = null;
    state.selectedA1 = null;
    renderSimState(nextState);
  } catch (err) {
    alert("执行失败: " + err.message);
  }
}

document.getElementById("btn-sim-start").addEventListener("click", async () => {
  const btn = document.getElementById("btn-sim-start");
  btn.disabled = true; btn.textContent = "启动中...";
  document.getElementById("sim-export-links").innerHTML = "";
  try {
    const res = await api("/api/sim/start", {
      method: "POST",
      body: JSON.stringify({
        p1_team_id: document.getElementById("sim-p1-team").value,
        p2_team_id: document.getElementById("sim-p2-team").value,
        battle_format: document.getElementById("sim-format").value,
        p2_agent_kind: document.getElementById("sim-p2-agent").value,
      }),
    });
    state.simSessionId = res.session_id;
    state.selectedA0 = null; state.selectedA1 = null;
    renderSimState(res);
  } catch (err) {
    alert("无法开始模拟对战: " + err.message);
  } finally {
    btn.disabled = false; btn.textContent = "▶ 开始交互模拟对战";
  }
});

document.getElementById("btn-sim-export").addEventListener("click", async () => {
  if (!state.simSessionId) return;
  const btn = document.getElementById("btn-sim-export");
  btn.disabled = true; btn.textContent = "生成报告中...";
  try {
    const res = await api(`/api/sim/${state.simSessionId}/export-report`, {
      method: "POST",
      body: JSON.stringify({ lang: state.lang }),
    });
    document.getElementById("sim-export-links").innerHTML = `
      <a href="${res.pdf_url}" target="_blank" style="color:#4ade80;font-weight:700;margin-right:8px;">📕 打开 PDF (${res.num_pages}页)</a>
      <a href="${res.overview_png_url}" target="_blank" style="color:var(--cyan);margin-right:8px;">🖼 总览 PNG</a>
      <a href="${res.json_url}" target="_blank" style="color:#cbd5e1;">JSON</a>
    `;
  } catch (err) {
    alert("导出报告失败: " + err.message);
  } finally {
    btn.disabled = false; btn.textContent = "📄 导出本局 PDF/PNG 复盘";
  }
});

document.getElementById("btn-sim-batch").addEventListener("click", async () => {
  const btn = document.getElementById("btn-sim-batch");
  const box = document.getElementById("batch-result-box");
  btn.disabled = true; btn.textContent = "批量模拟中...";
  box.style.display = "block";
  box.innerHTML = "⏳ 正在本地 Showdown 引擎执行 3 局自动对战并生成代表局复盘报告...";
  try {
    const res = await api("/api/sim/batch", {
      method: "POST",
      body: JSON.stringify({
        p1_team_id: document.getElementById("sim-p1-team").value,
        p2_team_id: document.getElementById("sim-p2-team").value,
        battle_format: document.getElementById("sim-format").value,
        p1_agent: "rl",
        p2_agent: document.getElementById("sim-p2-agent").value,
        n_games: 3,
        export_sample_report: true,
        lang: state.lang,
      }),
    });
    const rep = res.sample_report;
    box.innerHTML = `
      <div class="card-title">📊 批量模拟结果: ${res.p1_team} vs ${res.p2_team}</div>
      <div><b>P1 胜率: ${(res.p1_winrate * 100).toFixed(1)}%</b> (${res.p1_wins} 胜 / ${res.p2_wins} 负) · 平均回合数: ${res.avg_turns}
      ${rep ? ` · 代表局合理性: <b>${rep.rationality_score}/100</b> · <a href="${rep.pdf_url}" target="_blank" style="color:#4ade80;font-weight:700;">📕 打开 PDF 报告</a> · <a href="${rep.overview_png_url}" target="_blank" style="color:var(--cyan);">🖼 总览图</a>` : ""}</div>
    `;
  } catch (err) {
    box.innerHTML = `<span class="val-neg">批量模拟失败: ${err.message}</span>`;
  } finally {
    btn.disabled = false; btn.textContent = "📊 批量模拟 (3局 + 报告)";
  }
});

// --- TAB 2: Visual Bilingual Team Builder ---
function renderTeamList() {
  const box = document.getElementById("tb-team-list");
  box.innerHTML = state.teams.map((t) => `
    <div class="team-list-item ${t.team_id === state.activeTeamId ? "active" : ""}" data-tid="${t.team_id}">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <b>${fmtPair(t.name_zh, t.name_en)}</b>
        ${t.is_custom ? `<button class="btn danger sm" data-del-tid="${t.team_id}">删</button>` : `<span class="tag-chip">${t.archetype}</span>`}
      </div>
      <div class="mon-meta" style="margin-top:4px;">${(t.slots || []).map((s) => state.lang === "en" ? s.species_en : s.species_zh).join(" / ")}</div>
    </div>
  `).join("");

  box.querySelectorAll("[data-tid]").forEach((el) => {
    el.addEventListener("click", (e) => {
      if (e.target.dataset.delTid) return;
      loadTeamIntoEditor(el.dataset.tid);
    });
  });
  box.querySelectorAll("[data-del-tid]").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      if (!confirm("确认删除此自定义阵容？")) return;
      await api(`/api/teams/${btn.dataset.delTid}`, { method: "DELETE" });
      await refreshTeams();
    });
  });
}

function loadTeamIntoEditor(teamId) {
  const t = state.teams.find((x) => x.team_id === teamId);
  if (!t) return;
  state.activeTeamId = teamId;
  state.editorSlots = JSON.parse(JSON.stringify(t.slots || []));
  while (state.editorSlots.length < 6) {
    state.editorSlots.push({
      species_en: "", species_zh: "", item_en: "", item_zh: "", ability_en: "", ability_zh: "",
      tera_type_en: "Stellar", tera_type_zh: "星晶", nature_en: "Serious", nature_zh: "认真",
      level: 50,
      evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 },
      ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
      moves: [{ en: "", zh: "" }, { en: "", zh: "" }, { en: "", zh: "" }, { en: "", zh: "" }],
      stats_lv50: { hp: 150, atk: 100, def: 100, spa: 100, spd: 100, spe: 100 },
    });
  }
  document.getElementById("tb-name-zh").value = t.is_custom ? t.name_zh : `${t.name_zh} (改)`;
  document.getElementById("tb-name-en").value = t.is_custom ? t.name_en : `${t.name_en} Custom`;
  document.getElementById("tb-paste-text").value = t.paste || "";
  document.getElementById("tb-validate-banner").style.display = "none";
  renderTeamList();
  renderEditorSlots();
}

function renderEditorSlots() {
  const grid = document.getElementById("tb-slots-grid");
  grid.innerHTML = state.editorSlots.map((s, idx) => {
    const evSum = STAT_KEYS.reduce((a, k) => a + Number(s.evs?.[k] || 0), 0);
    const evColor = evSum > 510 ? "#ef4444" : (evSum >= 508 ? "#22c55e" : "#38bdf8");
    const spLabel = fmtPair(s.species_zh, s.species_en) || `空槽位 #${idx + 1}`;
    const mvs = s.moves || [];
    return `
      <div class="slot-editor" data-slot="${idx}">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <b style="color:var(--cyan);">#${idx + 1} ${spLabel}</b>
          <span style="font-size:11.5px;color:${evColor};font-weight:700;">EVs: ${evSum} / 510</span>
        </div>
        <div class="form-row">
          <div><label class="mon-meta">宝可梦 (中/英搜索)</label><input list="dl-species" data-field="species_en" value="${s.species_en || ""}" style="width:100%;" /></div>
          <div><label class="mon-meta">道具 Item</label><input list="dl-items" data-field="item_en" value="${s.item_en || ""}" style="width:100%;" /></div>
        </div>
        <div class="form-row">
          <div><label class="mon-meta">特性 Ability</label><input list="dl-abilities" data-field="ability_en" value="${s.ability_en || ""}" style="width:100%;" /></div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
            <div><label class="mon-meta">太晶 Tera</label><input list="dl-types" data-field="tera_type_en" value="${s.tera_type_en || ""}" style="width:100%;" /></div>
            <div><label class="mon-meta">性格 Nature</label><input list="dl-natures" data-field="nature_en" value="${s.nature_en || "Serious"}" style="width:100%;" /></div>
          </div>
        </div>
        <div class="form-row">
          ${[0, 1, 2, 3].map((mi) => `<input list="dl-moves" data-move="${mi}" placeholder="招式 #${mi + 1}" value="${mvs[mi]?.en || ""}" />`).join("")}
        </div>
        <div class="ev-grid">
          ${STAT_KEYS.map((sk) => `
            <div class="ev-cell">
              <div class="mon-meta">${STAT_LABELS[sk][state.lang === "en" ? "en" : "zh"]}</div>
              <input type="number" min="0" max="252" step="4" data-ev="${sk}" value="${s.evs?.[sk] || 0}" title="EV" />
              <input type="number" min="0" max="31" data-iv="${sk}" value="${s.ivs?.[sk] ?? 31}" title="IV" style="margin-top:2px;color:#94a3b8;" />
              <div class="stat-badge" data-stat-out="${sk}">${s.stats_lv50?.[sk] || "--"}</div>
            </div>
          `).join("")}
        </div>
      </div>
    `;
  }).join("");

  grid.querySelectorAll(".slot-editor").forEach((card) => {
    const idx = Number(card.dataset.slot);
    const slot = state.editorSlots[idx];

    card.querySelectorAll("[data-field]").forEach((inp) => {
      inp.addEventListener("change", async () => {
        slot[inp.dataset.field] = inp.value.trim();
        if (inp.dataset.field === "species_en") {
          const det = await api(`/api/species/${encodeURIComponent(slot.species_en)}`);
          if (det.found) {
            slot.species_en = det.en;
            slot.species_zh = det.zh;
            if (det.abilities.length) { slot.ability_en = det.abilities[0].en; slot.ability_zh = det.abilities[0].zh; }
          }
        }
        await updateSlotStats(idx);
        renderEditorSlots();
      });
    });

    card.querySelectorAll("[data-move]").forEach((inp) => {
      inp.addEventListener("change", () => {
        const mi = Number(inp.dataset.move);
        slot.moves[mi] = { en: inp.value.trim(), zh: inp.value.trim() };
      });
    });

    card.querySelectorAll("[data-ev]").forEach((inp) => {
      inp.addEventListener("change", async () => {
        slot.evs[inp.dataset.ev] = Math.max(0, Math.min(252, Number(inp.value) || 0));
        await updateSlotStats(idx);
        renderEditorSlots();
      });
    });

    card.querySelectorAll("[data-iv]").forEach((inp) => {
      inp.addEventListener("change", async () => {
        slot.ivs[inp.dataset.iv] = Math.max(0, Math.min(31, Number(inp.value) || 0));
        await updateSlotStats(idx);
        renderEditorSlots();
      });
    });
  });
}

async function updateSlotStats(idx) {
  const s = state.editorSlots[idx];
  if (!s.species_en) return;
  try {
    const res = await api("/api/stats/lv50", {
      method: "POST",
      body: JSON.stringify({ species: s.species_en, evs: s.evs, ivs: s.ivs, nature: s.nature_en || "Serious", level: 50 }),
    });
    s.stats_lv50 = res.stats;
  } catch (_e) {}
}

document.getElementById("btn-tb-toggle-paste").addEventListener("click", () => {
  const d = document.getElementById("tb-paste-drawer");
  d.style.display = d.style.display === "none" ? "block" : "none";
});

document.getElementById("btn-tb-import-paste").addEventListener("click", async () => {
  try {
    const res = await api("/api/teams/parse", {
      method: "POST",
      body: JSON.stringify({ paste: document.getElementById("tb-paste-text").value }),
    });
    state.editorSlots = res.slots;
    renderEditorSlots();
  } catch (err) { alert("解析 Paste 失败: " + err.message); }
});

document.getElementById("btn-tb-export-paste").addEventListener("click", async () => {
  const res = await api("/api/teams/export", {
    method: "POST",
    body: JSON.stringify({ slots: state.editorSlots }),
  });
  document.getElementById("tb-paste-text").value = res.paste;
});

document.getElementById("btn-tb-validate").addEventListener("click", async () => {
  const banner = document.getElementById("tb-validate-banner");
  banner.style.display = "block";
  banner.innerHTML = "⏳ 正在调用本地 Showdown TeamValidator 校验...";
  try {
    const res = await api("/api/teams/validate", {
      method: "POST",
      body: JSON.stringify({ slots: state.editorSlots, battle_format: document.getElementById("tb-format").value }),
    });
    if (res.valid) {
      banner.innerHTML = `<span class="val-pos">✅ 校验通过！该 6 只阵容完全符合 ${res.format} 官方 VGC 规则（道具条款 / 物种条款 / 合法配招）。</span>`;
    } else {
      banner.innerHTML = `<div class="val-neg">❌ 未通过 ${res.format} 规则校验：</div><ul>${res.errors.map((e) => `<li>${e}</li>`).join("")}</ul>`;
    }
  } catch (err) {
    banner.innerHTML = `<span class="val-neg">校验异常: ${err.message}</span>`;
  }
});

async function saveCurrentEditorTeam() {
  const nameZh = document.getElementById("tb-name-zh").value.trim() || "自定义VGC阵容";
  const nameEn = document.getElementById("tb-name-en").value.trim() || nameZh;
  const res = await api("/api/teams/save", {
    method: "POST",
    body: JSON.stringify({ name_zh: nameZh, name_en: nameEn, slots: state.editorSlots }),
  });
  await refreshTeams();
  state.activeTeamId = res.team.team_id;
  renderTeamList();
  return res.team;
}

document.getElementById("btn-tb-save").addEventListener("click", async () => {
  try {
    const saved = await saveCurrentEditorTeam();
    const banner = document.getElementById("tb-validate-banner");
    banner.style.display = "block";
    banner.innerHTML = `<span class="val-pos">💾 已保存自定义阵容「${saved.display_name}」（ID: ${saved.team_id}），现可直接用于模拟对战与 Meta 分析！</span>`;
  } catch (err) { alert("保存失败: " + err.message); }
});

document.getElementById("btn-tb-battle").addEventListener("click", async () => {
  try {
    const saved = await saveCurrentEditorTeam();
    document.getElementById("sim-p1-team").value = saved.team_id;
    document.querySelector('[data-tab="sim"]').click();
    document.getElementById("btn-sim-start").click();
  } catch (err) { alert("启动失败: " + err.message); }
});

// --- TAB 3: Live PlayShowdown In-Game Bridge (WebSocket + Manual Test) ---
function renderLiveSnapshot(an) {
  state.liveData = an;
  document.getElementById("live-room-title").textContent = `📡 实时房间: ${an.room_id || an.battle_tag} · Turn ${an.turn} (${an.phase}) · ${an.timestamp || ""}`;
  const wpEl = document.getElementById("live-winprob-badge");
  wpEl.textContent = `胜率 ${(an.win_prob * 100).toFixed(1)}%`;
  wpEl.className = `pill ${an.win_prob >= 0.5 ? "ok" : "warn"}`;
  document.getElementById("live-board-container").innerHTML = renderBoardHtml(an);
  document.getElementById("live-recs-container").innerHTML = renderRecsHtml(an, false);
  document.getElementById("live-heatmap-container").innerHTML = renderHeatmapHtml(an);
  document.getElementById("live-audit-box").innerHTML = renderAuditHtml(an);
}

function connectLiveWs() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
  const badge = document.getElementById("live-ws-status");
  ws.onopen = () => { badge.textContent = "WebSocket: 🟢 实时监听中"; badge.className = "pill ok"; };
  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === "live_analysis" && msg.data) renderLiveSnapshot(msg.data);
    if (msg.type === "rooms_snapshot" && msg.latest) {
      const keys = Object.keys(msg.latest);
      if (keys.length) renderLiveSnapshot(msg.latest[keys[keys.length - 1]]);
    }
  };
  ws.onclose = () => {
    badge.textContent = "WebSocket: 重连中..."; badge.className = "pill warn";
    setTimeout(connectLiveWs, 2500);
  };
}

document.getElementById("btn-live-toggle-manual").addEventListener("click", () => {
  const box = document.getElementById("live-manual-box");
  box.style.display = box.style.display === "none" ? "block" : "none";
});

document.getElementById("btn-live-send").addEventListener("click", async () => {
  try {
    const an = await api("/api/live/ingest", {
      method: "POST",
      body: JSON.stringify({
        room_id: document.getElementById("live-room-input").value.trim() || "live-room-1",
        username: document.getElementById("live-user-input").value.trim() || "Player",
        raw_chunk: document.getElementById("live-raw-input").value,
        reset: true,
      }),
    });
    renderLiveSnapshot(an);
  } catch (err) { alert("实时协议解析失败: " + err.message); }
});

document.getElementById("btn-live-demo").addEventListener("click", async () => {
  const sampleReq = {
    active: [
      {
        moves: [
          { move: "Electro Drift", id: "electrodrift", pp: 8, maxpp: 8, target: "normal", disabled: false },
          { move: "Draco Meteor", id: "dracometeor", pp: 8, maxpp: 8, target: "normal", disabled: false },
          { move: "Dazzling Gleam", id: "dazzlinggleam", pp: 16, maxpp: 16, target: "allAdjacentFoes", disabled: false },
          { move: "Volt Switch", id: "voltswitch", pp: 32, maxpp: 32, target: "normal", disabled: false },
        ],
        canTerastallize: "Fairy",
      },
      {
        moves: [
          { move: "Tailwind", id: "tailwind", pp: 24, maxpp: 24, target: "allySide", disabled: false },
          { move: "Moonblast", id: "moonblast", pp: 24, maxpp: 24, target: "normal", disabled: false },
          { move: "Encore", id: "encore", pp: 8, maxpp: 8, target: "normal", disabled: false },
          { move: "Light Screen", id: "lightscreen", pp: 48, maxpp: 48, target: "allySide", disabled: false },
        ],
        canTerastallize: "Dark",
      },
    ],
    side: {
      name: "Player",
      id: "p1",
      pokemon: [
        { ident: "p1: Miraidon", details: "Miraidon, L50", condition: "176/176", active: true, stats: { atk: 94, def: 120, spa: 187, spd: 135, spe: 205 }, moves: ["electrodrift", "dracometeor", "dazzlinggleam", "voltswitch"], baseAbility: "hadronengine", item: "choicespecs", teraType: "Fairy" },
        { ident: "p1: Whimsicott", details: "Whimsicott, L50, M", condition: "167/167", active: true, stats: { atk: 64, def: 106, spa: 97, spd: 95, spe: 184 }, moves: ["tailwind", "moonblast", "encore", "lightscreen"], baseAbility: "prankster", item: "covertcloak", teraType: "Dark" },
        { ident: "p1: Iron Hands", details: "Iron Hands, L50", condition: "239/239", active: false, stats: { atk: 201, def: 129, spa: 63, spd: 119, spe: 71 }, moves: ["fakeout", "drainpunch", "wildcharge", "heavyslam"], baseAbility: "quarkdrive", item: "assaultvest", teraType: "Bug" },
        { ident: "p1: Chi-Yu", details: "Chi-Yu, L50", condition: "131/131", active: false, stats: { atk: 76, def: 100, spa: 205, spd: 140, spe: 152 }, moves: ["heatwave", "darkpulse", "overheat", "snarl"], baseAbility: "beadsofruin", item: "choicescarf", teraType: "Ghost" },
      ],
    },
  };
  const demoChunk = [
    "|player|p1|Player|1|",
    "|player|p2|Opponent|2|",
    "|gametype|doubles",
    "|gen|9",
    "|tier|[Gen 9] VGC 2025 Reg I",
    "|poke|p1|Miraidon, L50|",
    "|poke|p1|Whimsicott, L50, M|",
    "|poke|p1|Iron Hands, L50|",
    "|poke|p1|Chi-Yu, L50|",
    "|poke|p2|Tornadus, L50, M|",
    "|poke|p2|Incineroar, L50, M|",
    "|poke|p2|Calyrex-Shadow, L50|",
    "|poke|p2|Urshifu-Rapid-Strike, L50, M|",
    "|showteam|p2|Tornadus||CovertCloak|Prankster|BleakwindStorm,Tailwind,RainDance,Protect|||M|||50|,,,,,Dark]Incineroar||SafetyGoggles|Intimidate|FakeOut,FlareBlitz,KnockOff,PartingShot|||M|||50|,,,,,Ghost]Calyrex-Shadow||FocusSash|AsOneSpectrier|AstralBarrage,Psychic,Protect,NastyPlot||||||50|,,,,,Ghost]Urshifu-Rapid-Strike||ChoiceScarf|UnseenFist|SurgingStrikes,CloseCombat,Uturn,AquaJet|||M|||50|,,,,,Water",
    "|start",
    "|switch|p1a: Miraidon|Miraidon, L50|176/176",
    "|switch|p1b: Whimsicott|Whimsicott, L50, M|167/167",
    "|switch|p2a: Tornadus|Tornadus, L50, M|100/100",
    "|switch|p2b: Incineroar|Incineroar, L50, M|100/100",
    "|-fieldstart|move: Electric Terrain|[from] ability: Hadron Engine|[of] p1a: Miraidon",
    "|turn|1",
    `|request|${JSON.stringify(sampleReq)}`,
  ].join("\n");

  const an = await api("/api/live/ingest", {
    method: "POST",
    body: JSON.stringify({ room_id: "battle-gen9vgc2025regi-demo", username: "Player", raw_chunk: demoChunk, reset: true }),
  });
  renderLiveSnapshot(an);
});

// --- Initialize Workbench ---
(async function init() {
  await Promise.all([refreshStatus(), loadDatalists(), refreshTeams()]);
  connectLiveWs();
  if (location.hash === "#live") document.querySelector('[data-tab="live"]').click();
})();
