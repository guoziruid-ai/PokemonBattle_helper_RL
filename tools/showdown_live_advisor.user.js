// ==UserScript==
// @name         Gen 9 VGC RL Live In-Game Advisor (宝可梦双打实时 AI 助手)
// @namespace    http://127.0.0.1:8080/
// @version      0.2.0
// @description  Streams live Pokémon Showdown VGC battle protocol to local vgc-rl engine and renders real-time bilingual Lead/Move recommendations & counterfactual EV inside the game UI.
// @match        https://play.pokemonshowdown.com/*
// @match        http://play.pokemonshowdown.com/*
// @match        http://*.psim.us/*
// @match        http://127.0.0.1:*/*
// @grant        none
// ==/UserScript==

(function () {
  "use strict";

  const API_BASE = "http://127.0.0.1:8080";
  let currentLang = "bilingual"; // "zh" | "en" | "bilingual"
  let activeRoomId = null;
  let lastAnalysis = null;
  let minimized = false;

  // --- Create Floating In-Game HUD ---
  const hud = document.createElement("div");
  hud.id = "vgc-rl-live-hud";
  Object.assign(hud.style, {
    position: "fixed",
    top: "56px",
    right: "14px",
    width: "360px",
    maxHeight: "82vh",
    overflowY: "auto",
    zIndex: "999999",
    background: "rgba(15, 23, 42, 0.94)",
    color: "#F8FAFC",
    border: "1px solid #38BDF8",
    borderRadius: "10px",
    boxShadow: "0 10px 30px rgba(0,0,0,0.45)",
    fontFamily: "'Microsoft YaHei', system-ui, sans-serif",
    fontSize: "12px",
    backdropFilter: "blur(6px)",
  });

  hud.innerHTML = `
    <div id="vgc-hud-header" style="display:flex;align-items:center;justify-content:space-between;padding:8px 10px;background:#1E293B;border-bottom:1px solid #334155;cursor:move;border-radius:10px 10px 0 0;">
      <div style="font-weight:700;color:#38BDF8;">⚡ VGC RL 实时助手</div>
      <div style="display:flex;gap:5px;align-items:center;">
        <select id="vgc-hud-lang" style="background:#0F172A;color:#E2E8F0;border:1px solid #475569;border-radius:4px;font-size:11px;padding:1px 4px;">
          <option value="bilingual">双语</option>
          <option value="zh">中文</option>
          <option value="en">EN</option>
        </select>
        <a href="${API_BASE}/#live" target="_blank" style="color:#93C5FD;text-decoration:none;font-size:11px;padding:2px 5px;border:1px solid #3B82F6;border-radius:4px;">大屏</a>
        <button id="vgc-hud-toggle" style="background:#334155;color:#F8FAFC;border:none;border-radius:4px;padding:2px 6px;cursor:pointer;">—</button>
      </div>
    </div>
    <div id="vgc-hud-body" style="padding:10px;">
      <div id="vgc-hud-status" style="color:#94A3B8;margin-bottom:6px;">等待进入 Gen 9 VGC 双打对战房间...</div>
      <div id="vgc-hud-content"></div>
    </div>
  `;
  document.body.appendChild(hud);

  // Draggable HUD header
  const header = hud.querySelector("#vgc-hud-header");
  let dragging = false, startX = 0, startY = 0, origLeft = 0, origTop = 0;
  header.addEventListener("mousedown", (e) => {
    if (e.target.tagName === "SELECT" || e.target.tagName === "BUTTON" || e.target.tagName === "A") return;
    dragging = true;
    const rect = hud.getBoundingClientRect();
    startX = e.clientX; startY = e.clientY;
    origLeft = rect.left; origTop = rect.top;
    hud.style.right = "auto";
    hud.style.left = origLeft + "px";
    hud.style.top = origTop + "px";
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    hud.style.left = (origLeft + e.clientX - startX) + "px";
    hud.style.top = (origTop + e.clientY - startY) + "px";
  });
  window.addEventListener("mouseup", () => { dragging = false; });

  hud.querySelector("#vgc-hud-lang").addEventListener("change", (e) => {
    currentLang = e.target.value;
    if (lastAnalysis) renderHud(lastAnalysis);
  });
  hud.querySelector("#vgc-hud-toggle").addEventListener("click", () => {
    minimized = !minimized;
    hud.querySelector("#vgc-hud-body").style.display = minimized ? "none" : "block";
    hud.querySelector("#vgc-hud-toggle").textContent = minimized ? "+" : "—";
  });

  function pickLabel(rec) {
    if (currentLang === "en") return rec.short_label_en || rec.description_en || rec.description;
    if (currentLang === "zh") return rec.short_label_zh || rec.description_zh || rec.description;
    return `${rec.short_label_zh || rec.short_label}<div style="font-size:10px;color:#94A3B8;">${rec.short_label_en || ""}</div>`;
  }

  function renderHud(data) {
    lastAnalysis = data;
    const statusEl = hud.querySelector("#vgc-hud-status");
    const contentEl = hud.querySelector("#vgc-hud-content");
    const wp = (data.win_prob * 100).toFixed(1);
    const wpCol = data.win_prob >= 0.5 ? "#22C55E" : "#F87171";

    statusEl.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span>🟢 ${data.room_id || data.battle_tag} · <b>T${data.turn}</b> (${data.phase})</span>
        <span style="font-weight:700;color:${wpCol};">胜率 ${wp}%</span>
      </div>
    `;

    const recs = (data.recommendations || []).slice(0, 4);
    if (!recs.length) {
      contentEl.innerHTML = `<div style="color:#94A3B8;">${data.finished ? "对局已结束" : "等待回合请求数据..."}</div>`;
      return;
    }

    let html = `<div style="font-weight:600;color:#CBD5E1;margin:6px 0 4px;">Top 推荐决策 (概率 | 推演 EV | 下限)</div>`;
    recs.forEach((r, idx) => {
      const badge = r.is_best_ev ? `<span style="background:#16A34A;color:#fff;padding:1px 4px;border-radius:3px;font-size:10px;margin-right:4px;">最优EV</span>` : "";
      const hbadge = r.is_heuristic_best ? `<span style="background:#0284C7;color:#fff;padding:1px 4px;border-radius:3px;font-size:10px;margin-right:4px;">启发式</span>` : "";
      const evCol = r.expected_outcome_score >= 0 ? "#4ADE80" : "#FCA5A5";
      html += `
        <div style="background:#1E293B;border:1px solid ${r.is_best_ev ? "#22C55E" : "#334155"};border-radius:6px;padding:6px 8px;margin-bottom:5px;">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:6px;">
            <div style="flex:1;line-height:1.35;"><b>#${idx + 1}</b> ${badge}${hbadge}${pickLabel(r)}</div>
            <div style="text-align:right;white-space:nowrap;">
              <div style="color:#38BDF8;font-weight:700;">${(r.policy_prob * 100).toFixed(1)}%</div>
              <div style="color:${evCol};font-size:11px;">EV ${r.expected_outcome_score >= 0 ? "+" : ""}${r.expected_outcome_score.toFixed(2)}</div>
              <div style="color:#94A3B8;font-size:10px;">下限 ${r.worst_case_score >= 0 ? "+" : ""}${r.worst_case_score.toFixed(2)}</div>
            </div>
          </div>
        </div>
      `;
    });

    if (data.opp_responses && data.opp_responses.length) {
      html += `<div style="font-size:11px;color:#94A3B8;margin-top:6px;"><b>对手高概率应对:</b> `;
      html += data.opp_responses.map((o) => `${currentLang === "en" ? o.short_label_en : o.short_label_zh}(${Math.round(o.prob * 100)}%)`).join(" · ");
      html += `</div>`;
    }
    contentEl.innerHTML = html;
  }

  async function pushChunk(roomId, rawChunk, isInit) {
    const username = (window.app && window.app.user && window.app.user.get("name")) || "Player";
    try {
      const resp = await fetch(`${API_BASE}/api/live/ingest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ room_id: roomId, raw_chunk: rawChunk, username, reset: isInit }),
      });
      if (resp.ok) {
        const data = await resp.json();
        renderHud(data);
      }
    } catch (err) {
      const statusEl = hud.querySelector("#vgc-hud-status");
      statusEl.innerHTML = `<span style="color:#FBBF24;">⚠ 未连接到本地分析服务 (${API_BASE})，请先运行 scripts/run_workbench.py</span>`;
    }
  }

  function hookShowdownApp() {
    if (!window.app || typeof window.app.receive !== "function") {
      setTimeout(hookShowdownApp, 800);
      return;
    }
    if (window.app.__vgcRlHooked) return;
    window.app.__vgcRlHooked = true;

    const origReceive = window.app.receive.bind(window.app);
    window.app.receive = function (data) {
      try {
        if (typeof data === "string" && data.startsWith(">battle-")) {
          const nl = data.indexOf("\n");
          const roomId = (nl > 0 ? data.slice(1, nl) : data.slice(1)).trim();
          const body = nl > 0 ? data.slice(nl + 1) : "";
          const isInit = body.includes("|init|battle");
          activeRoomId = roomId;
          // Forward whenever battle receives request, showteam, turn, switch, damage, or win
          if (
            isInit ||
            body.includes("|request|") ||
            body.includes("|showteam|") ||
            body.includes("|turn|") ||
            body.includes("|poke|") ||
            body.includes("|switch|") ||
            body.includes("|-damage|") ||
            body.includes("|win|")
          ) {
            pushChunk(roomId, body, isInit);
          }
        }
      } catch (_e) {}
      return origReceive(data);
    };
    console.log("[VGC-RL] Hooked PlayShowdown live protocol receiver ->", API_BASE);
  }

  hookShowdownApp();
})();
