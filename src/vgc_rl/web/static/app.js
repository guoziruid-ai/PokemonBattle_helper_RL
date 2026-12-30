/* Gen 9 VGC RL 3-Level Game-Theoretic & Complete Showdown Pokédex Workbench Frontend
 * - Strict 2-mode full-page & database i18n ("zh" | "en"); bilingual ONLY on the language control.
 * - Universal searchable Showdown picker for Pokémon, Moves (legal learnset + all), Items, and Abilities.
 * - Native localized <select> dropdowns for Tera Types (19) and Natures (25) — zero <datalist> traps.
 */

const state = {
  lang: localStorage.getItem("vgc_lang") === "en" ? "en" : "zh",
  iesdsOnly: true,
  teams: [],
  formats: [],
  typesList: [],
  naturesList: [],
  i18nMaps: { species: {}, moves: {}, items: {}, abilities: {}, types: {}, natures: {} },
  pokemonDetailCache: {},
  dbSummary: null,
  statusData: null,
  activeTeamId: null,
  editorSlots: [],
  simSessionId: null,
  simData: null,
  turnCollapsedMap: {},
  feedOrder: "desc",
  feedFilter: "all",
  feedUnbounded: false,
  selectedA0: null,
  selectedA1: null,
  liveData: null,
  scenarioPresets: [],
  scenarioSpec: null,
  scenarioAnalysis: null,
  metaSelectedIds: new Set(),
  metaResult: null,
  pickerState: { kind: "species", species: "", allowClear: false, onSelect: null },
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

function T(key) {
  return window.VGCI18n ? window.VGCI18n.t(state.lang, key) : key;
}

function L(zhText, enText) {
  return state.lang === "en" ? enText : zhText;
}

function fmtPair(zh, en) {
  return state.lang === "en" ? (en || zh || "") : (zh || en || "");
}

function normKey(s) {
  return String(s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
}

function escHtml(s) {
  return String(s || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function trEntity(cat, rawVal) {
  const raw = String(rawVal || "").trim();
  if (!raw) return "";
  const map = state.i18nMaps[cat] || {};
  const pair = map[raw] || map[raw.toLowerCase()] || map[normKey(raw)];
  if (pair) return state.lang === "en" ? pair.en : pair.zh;
  return raw;
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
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
    return `rgba(22, ${g}, 74, ${0.32 + v * 0.55})`;
  }
  const r = Math.round(120 + (-v) * 110);
  return `rgba(${r}, 38, 38, ${0.32 + (-v) * 0.55})`;
}

function renderSprite(speciesEn, opts = {}) {
  if (window.VGCShowdownDex) {
    return window.VGCShowdownDex.renderSpriteHtml(speciesEn, opts);
  }
  return "";
}

function typeBadgeHtml(tEn, tZh) {
  return window.VGCShowdownDex
    ? window.VGCShowdownDex.renderTypeBadge(tEn, tZh, state.lang)
    : `<span class="tag-chip">${escHtml(fmtPair(tZh, tEn))}</span>`;
}

function renderTeraSelectHtml(currentVal, attrsStr, includeEmpty = false) {
  const curNorm = normKey(currentVal);
  const types = state.typesList.length
    ? state.typesList
    : [
        { en: "Stellar", zh: "星晶" }, { en: "Normal", zh: "一般" }, { en: "Fire", zh: "火" },
        { en: "Water", zh: "水" }, { en: "Electric", zh: "电" }, { en: "Grass", zh: "草" },
        { en: "Ice", zh: "冰" }, { en: "Fighting", zh: "格斗" }, { en: "Poison", zh: "毒" },
        { en: "Ground", zh: "地面" }, { en: "Flying", zh: "飞行" }, { en: "Psychic", zh: "超能力" },
        { en: "Bug", zh: "虫" }, { en: "Rock", zh: "岩石" }, { en: "Ghost", zh: "幽灵" },
        { en: "Dragon", zh: "龙" }, { en: "Dark", zh: "恶" }, { en: "Steel", zh: "钢" },
        { en: "Fairy", zh: "妖精" },
      ];
  const emptyOpt = includeEmpty ? `<option value="">${L("未知/无太晶", "None / Hidden")}</option>` : "";
  return `<select ${attrsStr}>${emptyOpt}${types.map((t) => {
    const sel = normKey(t.en) === curNorm ? "selected" : "";
    return `<option value="${escHtml(t.en)}" ${sel}>${escHtml(fmtPair(t.zh, t.en))}</option>`;
  }).join("")}</select>`;
}

function renderNatureSelectHtml(currentVal, attrsStr) {
  const curNorm = normKey(currentVal || "Serious");
  const list = state.naturesList.length
    ? state.naturesList
    : [{ name_en: "Serious", name_zh: "认真", plus_stat: "", minus_stat: "" }];
  return `<select ${attrsStr}>${list.map((n) => {
    const sel = normKey(n.name_en) === curNorm ? "selected" : "";
    const mod = n.plus_stat && n.minus_stat
      ? ` (+${STAT_LABELS[n.plus_stat][state.lang]} -${STAT_LABELS[n.minus_stat][state.lang]})`
      : "";
    return `<option value="${escHtml(n.name_en)}" ${sel}>${escHtml(fmtPair(n.name_zh, n.name_en) + mod)}</option>`;
  }).join("")}</select>`;
}

function renderPickButtonHtml(displayVal, placeholder, attrsStr) {
  const hasVal = Boolean(String(displayVal || "").trim());
  return `<button type="button" class="pick-field-btn ${hasVal ? "" : "empty"}" ${attrsStr}>
    <span class="pick-val">${escHtml(hasVal ? displayVal : placeholder)}</span>
    <span class="pick-caret">▾</span>
  </button>`;
}

// --- STRICT 2-MODE FULL-PAGE I18N SYNC ---
function applyStaticI18n() {
  document.title = T("page_title");
  document.documentElement.lang = state.lang === "en" ? "en" : "zh-CN";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n;
    if (key) el.textContent = T(key);
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const key = el.dataset.i18nPlaceholder;
    if (key) el.placeholder = T(key);
  });
  updateIesdsButtons();
}

function updateIesdsButtons() {
  const lbl = state.iesdsOnly ? T("iesds_on") : T("iesds_off");
  ["btn-toggle-iesds-sim", "btn-toggle-iesds-sc", "btn-toggle-iesds-live"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) {
      el.textContent = lbl;
      el.className = state.iesdsOnly ? "btn sm primary" : "btn sm";
    }
  });
}

function toggleIesds() {
  state.iesdsOnly = !state.iesdsOnly;
  updateIesdsButtons();
  if (state.simData) renderSimState(state.simData);
  if (state.scenarioAnalysis) renderScenarioResult(state.scenarioAnalysis);
  if (state.liveData) renderLiveSnapshot(state.liveData);
}

function applyFullLanguageRefresh() {
  applyStaticI18n();
  renderStatusPills();
  populateFormatSelects();
  populateTypeSelects();
  populateTeamSelects();
  populateScenarioPresetSelect();
  renderSimTeamsStrip();
  renderTeamList();
  renderEditorSlots();
  renderMetaTeamPool();
  renderScenarioMonsEditor();
  renderDexSummary();
  if (state.simData) renderSimState(state.simData);
  if (state.scenarioAnalysis) renderScenarioResult(state.scenarioAnalysis);
  if (state.liveData) renderLiveSnapshot(state.liveData);
  refreshActiveDexTab();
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

const langSelectEl = document.getElementById("global-lang");
langSelectEl.value = state.lang;
langSelectEl.addEventListener("change", (e) => {
  state.lang = e.target.value === "en" ? "en" : "zh";
  localStorage.setItem("vgc_lang", state.lang);
  applyFullLanguageRefresh();
});

["btn-toggle-iesds-sim", "btn-toggle-iesds-sc", "btn-toggle-iesds-live"].forEach((id) => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("click", toggleIesds);
});

["sim-depth", "sim-risk-mode", "sim-ots-mode"].forEach((id) => {
  document.getElementById(id).addEventListener("change", async () => {
    if (!state.simSessionId) return;
    try {
      const updated = await api(`/api/sim/${state.simSessionId}/settings`, {
        method: "POST",
        body: JSON.stringify({
          lookahead_depth: Number(document.getElementById("sim-depth").value),
          risk_mode: document.getElementById("sim-risk-mode").value,
          ots_mode: document.getElementById("sim-ots-mode").value === "true",
        }),
      });
      renderSimState(updated);
    } catch (_e) {}
  });
});

// --- Status & Database Bootstrap ---
function renderStatusPills() {
  const st = state.statusData;
  if (!st) return;
  const gpuEl = document.getElementById("status-gpu");
  const ckpt = st.checkpoint ? st.checkpoint.split(/[\\/]/).pop() : L("未训练权重", "Untrained");
  gpuEl.textContent = `${L("推理设备", "Device")}: ${st.device.toUpperCase()} | ${ckpt}`;
  gpuEl.className = "pill ok";
  const sdEl = document.getElementById("status-sd");
  sdEl.textContent = `Showdown :${st.showdown_port} ${st.showdown_online ? T("status_online") : T("status_offline")}`;
  sdEl.className = st.showdown_online ? "pill ok" : "pill warn";
}

async function refreshStatus() {
  try {
    state.statusData = await api("/api/status");
    renderStatusPills();
  } catch (_e) {}
}

function populateTypeSelects() {
  const tOpts = `<option value="">${T("opt_all_types")}</option>` + state.typesList
    .filter((it) => it.en.toLowerCase() !== "stellar")
    .map((it) => `<option value="${escHtml(it.en)}">${escHtml(fmtPair(it.zh, it.en))}</option>`)
    .join("");
  ["dex-poke-type", "dex-move-type"].forEach((id) => {
    const el = document.getElementById(id);
    if (!el) return;
    const prev = el.value;
    el.innerHTML = tOpts;
    if (prev) el.value = prev;
  });
}

async function loadCoreMetadata() {
  const [smapRes, i18nRes, typesRes, natRes] = await Promise.allSettled([
    api("/api/db/sprite-map"),
    api("/api/db/i18n-maps"),
    api("/api/catalog/types?limit=30"),
    api("/api/db/natures"),
  ]);
  if (smapRes.status === "fulfilled" && window.VGCShowdownDex && smapRes.value.map) {
    window.VGCShowdownDex.setSpriteMap(smapRes.value.map);
  }
  if (i18nRes.status === "fulfilled" && i18nRes.value.maps) {
    state.i18nMaps = i18nRes.value.maps;
  }
  if (typesRes.status === "fulfilled" && typesRes.value.items) {
    const items = typesRes.value.items;
    const hasStellar = items.some((x) => x.en.toLowerCase() === "stellar");
    state.typesList = hasStellar ? items : [{ id: "stellar", en: "Stellar", zh: "星晶" }, ...items];
    populateTypeSelects();
  }
  if (natRes.status === "fulfilled" && natRes.value.natures) {
    state.naturesList = natRes.value.natures;
  }
}

function isChampionsFmt(fmt) {
  return String(fmt || "").toLowerCase().includes("champions");
}

function populateFormatSelects() {
  if (!state.formats.length) return;
  const topFormats = state.formats.slice(0, 18);
  const optsHtml = topFormats
    .map((f) => `<option value="${escHtml(f.id)}">${escHtml(fmtPair(f.name_zh, f.name_en))}</option>`)
    .join("");
  ["sim-format", "sc-format", "meta-format", "tb-format"].forEach((id) => {
    const sel = document.getElementById(id);
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = optsHtml;
    if (prev && topFormats.some((f) => f.id === prev)) {
      sel.value = prev;
    } else if (topFormats.some((f) => f.id === "gen9vgc2025regi")) {
      sel.value = "gen9vgc2025regi";
    }
  });
}

async function loadFormatsFromDb() {
  try {
    const res = await api("/api/db/formats");
    state.formats = res.formats || [];
    populateFormatSelects();
  } catch (_e) {}
}

function renderMiniSpriteStrip(slots, size = 30) {
  return `<div class="mini-sprite-strip">${(slots || []).slice(0, 6).map((s) => {
    const spEn = s.species_en || s.en || s.species || "";
    const spZh = s.species_zh || s.zh || trEntity("species", spEn);
    return `<span title="${escHtml(fmtPair(spZh, spEn))}">${renderSprite(spEn, { size, spriteId: s.sprite_id, types: s.types })}</span>`;
  }).join("")}</div>`;
}

function renderSimTeamsStrip() {
  const box = document.getElementById("sim-teams-strip");
  if (!box || !state.teams.length) return;
  const t1 = state.teams.find((t) => t.team_id === document.getElementById("sim-p1-team").value) || state.teams[0];
  const t2 = state.teams.find((t) => t.team_id === document.getElementById("sim-p2-team").value) || state.teams[1] || state.teams[0];
  const mkCard = (t, isOpp) => `
    <div class="team-strip-card ${isOpp ? "opp" : ""}">
      <div>
        <span class="tag-chip ${isOpp ? "red" : "blue"}">${isOpp ? L("对手 P2", "Opp P2") : L("我方 P1", "Own P1")}</span>
        <b>${escHtml(fmtPair(t.name_zh, t.name_en))}</b>
        ${t.regulation ? `<span class="tag-chip purple">${escHtml(t.regulation === "自定义" ? L("自定义", "Custom") : t.regulation)}</span>` : ""}
      </div>
      ${renderMiniSpriteStrip(t.slots, 34)}
    </div>
  `;
  box.innerHTML = mkCard(t1, false) + mkCard(t2, true);
}

async function refreshTeams() {
  const res = await api("/api/teams");
  state.teams = res.teams;
  if (state.metaSelectedIds.size === 0) {
    state.teams.slice(0, 4).forEach((t) => state.metaSelectedIds.add(t.team_id));
  }
  populateTeamSelects();
  renderSimTeamsStrip();
  renderTeamList();
  renderMetaTeamPool();
  if (!state.editorSlots.length && state.teams.length) {
    loadTeamIntoEditor(state.teams[0].team_id);
  }
}

function populateTeamSelects() {
  const s1 = document.getElementById("sim-p1-team");
  const s2 = document.getElementById("sim-p2-team");
  const mc = document.getElementById("meta-candidate");
  const scMy = document.getElementById("sc-import-my-team");
  const scOpp = document.getElementById("sc-import-opp-team");
  const prev1 = s1.value, prev2 = s2.value, prevC = mc ? mc.value : "";
  const prevScMy = scMy ? scMy.value : "", prevScOpp = scOpp ? scOpp.value : "";
  const customPrefix = L("[自定义] ", "[Custom] ");
  const opts = state.teams
    .map((t) => `<option value="${escHtml(t.team_id)}">${t.is_custom ? customPrefix : ""}${escHtml(fmtPair(t.name_zh, t.name_en))}</option>`)
    .join("");
  s1.innerHTML = opts;
  s2.innerHTML = opts;
  if (mc) mc.innerHTML = `<option value="">${T("opt_meta_all")}</option>${opts}`;
  if (scMy) {
    scMy.innerHTML = opts;
    if (prevScMy && state.teams.some((t) => t.team_id === prevScMy)) scMy.value = prevScMy;
  }
  if (scOpp) {
    scOpp.innerHTML = opts;
    if (prevScOpp && state.teams.some((t) => t.team_id === prevScOpp)) scOpp.value = prevScOpp;
    else if (state.teams.length > 1) scOpp.value = state.teams[1].team_id;
  }
  if (prev1 && state.teams.some((t) => t.team_id === prev1)) s1.value = prev1;
  if (prev2 && state.teams.some((t) => t.team_id === prev2)) s2.value = prev2;
  else if (state.teams.length > 1) s2.value = state.teams[1].team_id;
  if (mc && prevC && state.teams.some((t) => t.team_id === prevC)) mc.value = prevC;
}

// --- UNIVERSAL SEARCHABLE SHOWDOWN CATALOG PICKER MODAL (Species / Move / Item / Ability) ---
let pickerTimer = null;

async function getPokemonDetailCached(speciesName) {
  const k = normKey(speciesName);
  if (!k) return null;
  if (state.pokemonDetailCache[k]) return state.pokemonDetailCache[k];
  try {
    const det = await api(`/api/db/pokemon/${encodeURIComponent(speciesName)}`);
    state.pokemonDetailCache[k] = det;
    return det;
  } catch (_e) {
    return null;
  }
}

function openCatalogPicker(kind, opts, onSelect) {
  state.pickerState = {
    kind,
    species: opts?.species || "",
    battleFormat: opts?.battleFormat || "",
    allowClear: Boolean(opts?.allowClear),
    onSelect,
  };
  const modal = document.getElementById("species-picker-modal");
  const titleEl = document.getElementById("picker-modal-title");
  const qEl = document.getElementById("picker-q");
  const typeEl = document.getElementById("picker-type");
  const catEl = document.getElementById("picker-cat");
  const clearBtn = document.getElementById("btn-picker-clear");
  const extraWrap = document.getElementById("picker-extra-toggle-wrap");
  const extraChk = document.getElementById("picker-extra-toggle");
  const extraLbl = document.getElementById("picker-extra-toggle-lbl");

  titleEl.textContent = opts?.title || L("🔄 选择项目", "🔄 Select");
  qEl.value = "";
  clearBtn.style.display = state.pickerState.allowClear ? "inline-flex" : "none";
  typeEl.style.display = "none";
  catEl.style.display = "none";
  extraWrap.style.display = "none";
  extraChk.checked = false;

  const typeOpts = `<option value="">${T("opt_all_types")}</option>` + state.typesList
    .filter((it) => it.en.toLowerCase() !== "stellar")
    .map((it) => `<option value="${escHtml(it.en)}">${escHtml(fmtPair(it.zh, it.en))}</option>`)
    .join("");

  if (kind === "species") {
    qEl.placeholder = T("ph_dex_poke");
    typeEl.innerHTML = typeOpts;
    typeEl.style.display = "inline-block";
    catEl.innerHTML = `
      <option value="champions_md">${T("opt_cat_champ_md")}</option>
      <option value="champions_new_mega">${T("opt_cat_champ_new_mega")}</option>
      <option value="mega">${T("opt_cat_mega")}</option>
      <option value="champions_mb">${T("opt_cat_champ_mb")}</option>
      <option value="gen9_legal">${T("opt_cat_gen9")}</option>
      <option value="restricted">${T("opt_cat_restricted")}</option>
      <option value="paradox">${T("opt_cat_paradox")}</option>
      <option value="sublegend">${T("opt_cat_sublegend")}</option>
      <option value="">${T("opt_cat_all")}</option>
    `;
    catEl.value = isChampionsFmt(opts?.battleFormat) ? "champions_md" : "gen9_legal";
    catEl.style.display = "inline-block";
  } else if (kind === "move") {
    qEl.placeholder = T("ph_dex_move");
    typeEl.innerHTML = typeOpts;
    typeEl.style.display = "inline-block";
    catEl.innerHTML = `
      <option value="">${T("opt_all_cats")}</option>
      <option value="Physical">${T("opt_cat_phys")}</option>
      <option value="Special">${T("opt_cat_spec")}</option>
      <option value="Status">${T("opt_cat_stat")}</option>
    `;
    catEl.style.display = "inline-block";
    if (state.pickerState.species) {
      extraWrap.style.display = "inline-flex";
      extraLbl.textContent = T("chk_all_moves");
    }
  } else if (kind === "item") {
    qEl.placeholder = T("ph_dex_item");
    catEl.innerHTML = `
      <option value="">${T("opt_all_cats")}</option>
      <option value="megastone">${T("opt_item_mega")}</option>
      <option value="choice">${T("opt_item_choice")}</option>
      <option value="defensive">${T("opt_item_def")}</option>
      <option value="offensive">${T("opt_item_off")}</option>
      <option value="berry">${T("opt_item_berry")}</option>
      <option value="other">${T("opt_item_other")}</option>
    `;
    catEl.style.display = "inline-block";
    extraWrap.style.display = "inline-flex";
    extraChk.checked = true;
    extraLbl.textContent = isChampionsFmt(opts?.battleFormat) ? T("chk_champ_items") : T("chk_vgc_items");
  } else if (kind === "ability") {
    qEl.placeholder = T("ph_dex_ab");
    extraWrap.style.display = "inline-flex";
    extraChk.checked = false;
    extraLbl.textContent = T("chk_vgc_ab");
  }

  modal.style.display = "flex";
  qEl.focus();
  searchCatalogPicker();
}

function closeCatalogPicker() {
  document.getElementById("species-picker-modal").style.display = "none";
  state.pickerState.onSelect = null;
}

async function searchCatalogPicker() {
  const ps = state.pickerState;
  const q = document.getElementById("picker-q").value.trim();
  const tf = document.getElementById("picker-type").value;
  const cat = document.getElementById("picker-cat").value;
  const extraOn = document.getElementById("picker-extra-toggle").checked;
  const grid = document.getElementById("picker-grid");
  const cntEl = document.getElementById("picker-count");

  if (ps.kind === "species") {
    grid.className = "picker-grid";
    const res = await api(`/api/db/pokemon?q=${encodeURIComponent(q)}&type_filter=${encodeURIComponent(tf)}&category=${encodeURIComponent(cat)}&sort=bst&limit=60`);
    cntEl.textContent = L(`共匹配 ${res.total} 只宝可梦（点击立即替换）`, `${res.total} Pokémon matched (click to select)`);
    grid.innerHTML = res.items.map((p) => {
      const typesHtml = p.types_en.map((te, i) => typeBadgeHtml(te, p.types_zh[i])).join("");
      return `
        <div class="picker-card" data-pick-val="${escHtml(p.name_en)}">
          ${renderSprite(p.name_en, { size: 46, spriteId: p.sprite_id, types: p.types_en })}
          <div style="flex:1;min-width:0;">
            <div style="font-weight:700;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${escHtml(fmtPair(p.name_zh, p.name_en))}</div>
            <div style="margin:2px 0;">${typesHtml}</div>
            <div class="mon-meta">BST ${p.bst} · ${STAT_LABELS.spe[state.lang]} ${p.stats.spe}</div>
          </div>
        </div>
      `;
    }).join("");
  } else if (ps.kind === "move") {
    grid.className = "picker-list-grid";
    let items = [];
    let isLearnset = false;
    const useChampLS = isChampionsFmt(ps.battleFormat);
    if (ps.species && !extraOn) {
      const det = await getPokemonDetailCached(ps.species);
      const pool = (useChampLS && det?.champions_learnset?.length) ? det.champions_learnset : det?.learnset;
      if (pool?.length) {
        isLearnset = true;
        const ql = q.toLowerCase();
        items = pool.filter((m) => {
          if (tf && (m.type_en || "").toLowerCase() !== tf.toLowerCase()) return false;
          if (cat && (m.category || "").toLowerCase() !== cat.toLowerCase()) return false;
          if (ql) {
            const hay = `${m.name_en} ${m.name_zh} ${m.short_desc_en || ""} ${m.short_desc_zh || ""}`.toLowerCase();
            if (!hay.includes(ql)) return false;
          }
          return true;
        });
      }
    }
    if (!isLearnset) {
      const res = await api(`/api/db/moves?q=${encodeURIComponent(q)}&type_filter=${encodeURIComponent(tf)}&category=${encodeURIComponent(cat)}&limit=100`);
      items = res.items;
    }
    cntEl.textContent = isLearnset
      ? L(`${trEntity("species", ps.species)} ${useChampLS ? "Champions " : ""}合法技能池：共 ${items.length} 个招式（点击选择）`, `${trEntity("species", ps.species)} ${useChampLS ? "Champions " : ""}Legal Learnset: ${items.length} moves (click to select)`)
      : L(`全部招式库：显示 ${items.length} 个招式（点击选择）`, `All Moves: showing ${items.length} moves (click to select)`);
    const catLbl = (c) => c === "Physical" ? T("opt_cat_phys") : (c === "Special" ? T("opt_cat_spec") : T("opt_cat_stat"));
    const catCls = (c) => c === "Physical" ? "red" : (c === "Special" ? "blue" : "");
    grid.innerHTML = items.slice(0, 120).map((m) => {
      const desc = state.lang === "en" ? (m.short_desc_en || "") : (m.short_desc_zh || m.short_desc_en || "");
      const bp = useChampLS ? (m.champions_bp ?? m.base_power) : m.base_power;
      const acc = useChampLS ? (m.champions_acc ?? m.accuracy) : m.accuracy;
      const pp = useChampLS ? (m.champions_pp ?? m.pp) : m.pp;
      const cNote = useChampLS && m.is_champions_changed ? (state.lang === "en" ? m.champions_note_en : m.champions_note_zh) : "";
      return `
        <div class="picker-item-card ${m.vgc_common ? "pinned" : ""}" data-pick-val="${escHtml(m.name_en)}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;margin-bottom:3px;">
            <b>${escHtml(fmtPair(m.name_zh, m.name_en))}</b>
            <div>${typeBadgeHtml(m.type_en, m.type_zh)}<span class="tag-chip ${catCls(m.category)}">${catLbl(m.category)}</span></div>
          </div>
          <div class="mon-meta" style="margin-bottom:3px;">
            ${L("威力", "BP")}: <b>${bp || "-"}</b> · ${L("命中", "Acc")}: ${acc}% · PP: ${pp || "-"} ${m.priority ? `· ${L("优先", "Prio")} ${m.priority > 0 ? "+" : ""}${m.priority}` : ""}
            ${cNote ? `<span class="tag-chip purple">⚡ ${escHtml(cNote)}</span>` : ""}
          </div>
          <div class="mon-meta" style="color:#cbd5e1;line-height:1.35;">${escHtml(desc)}</div>
        </div>
      `;
    }).join("");
  } else if (ps.kind === "item") {
    grid.className = "picker-list-grid";
    const champMode = isChampionsFmt(ps.battleFormat);
    const vgcOnly = !champMode && extraOn && !q && !cat;
    const champOnly = champMode && extraOn;
    const res = await api(`/api/db/items?q=${encodeURIComponent(q)}&category=${encodeURIComponent(cat)}&vgc_only=${vgcOnly}&champions_only=${champOnly}&limit=100`);
    cntEl.textContent = L(`共匹配 ${res.total} 件道具（显示前 ${res.items.length} 件，点击选择）`, `${res.total} items matched (showing ${res.items.length}, click to select)`);
    grid.innerHTML = res.items.map((it) => {
      const desc = state.lang === "en" ? (it.short_desc_en || "") : (it.short_desc_zh || it.short_desc_en || "");
      return `
        <div class="picker-item-card ${it.vgc_common || it.is_mega_stone ? "pinned" : ""}" data-pick-val="${escHtml(it.name_en)}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;margin-bottom:3px;">
            <b>${it.is_mega_stone ? "🧬" : "🎒"} ${escHtml(fmtPair(it.name_zh, it.name_en))}</b>
            <div>${it.is_mega_stone ? `<span class="tag-chip purple">Mega</span>` : ""}${it.vgc_common ? `<span class="tag-chip blue">VGC</span>` : ""}</div>
          </div>
          <div class="mon-meta" style="color:#cbd5e1;line-height:1.35;">${escHtml(desc)}</div>
        </div>
      `;
    }).join("");
  } else if (ps.kind === "ability") {
    grid.className = "picker-list-grid";
    let pinnedIds = new Set();
    let pinnedCards = "";
    if (ps.species && !q) {
      const det = await getPokemonDetailCached(ps.species);
      if (det && det.abilities?.length) {
        det.abilities.forEach((a) => pinnedIds.add(a.id));
        pinnedCards = det.abilities.map((a) => `
          <div class="picker-item-card pinned" data-pick-val="${escHtml(a.en)}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;margin-bottom:3px;">
              <b>✨ ${escHtml(fmtPair(a.zh, a.en))}</b>
              <span class="tag-chip purple">${a.is_hidden ? L("合法梦特", "Legal HA") : L("合法特性", "Legal")}</span>
            </div>
            <div class="mon-meta" style="color:#cbd5e1;">${L("当前宝可梦原生合法特性", "Native legal ability for this Pokémon")}</div>
          </div>
        `).join("");
      }
    }
    const res = await api(`/api/db/abilities?q=${encodeURIComponent(q)}&vgc_only=${extraOn}&limit=80`);
    const others = res.items.filter((a) => !pinnedIds.has(a.id));
    cntEl.textContent = L(`共匹配 ${res.total} 个特性（当前宝可梦合法特性已置顶）`, `${res.total} abilities matched (legal abilities pinned at top)`);
    grid.innerHTML = pinnedCards + others.map((ab) => {
      const desc = state.lang === "en" ? (ab.short_desc_en || "") : (ab.short_desc_zh || ab.short_desc_en || "");
      return `
        <div class="picker-item-card" data-pick-val="${escHtml(ab.name_en)}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;margin-bottom:3px;">
            <b>✨ ${escHtml(fmtPair(ab.name_zh, ab.name_en))}</b>
            <span class="tag-chip">${L("评级", "Rating")} ${Number(ab.rating || 0).toFixed(1)}</span>
          </div>
          <div class="mon-meta" style="color:#cbd5e1;line-height:1.35;">${escHtml(desc)}</div>
        </div>
      `;
    }).join("");
  }

  grid.querySelectorAll("[data-pick-val]").forEach((card) => {
    card.addEventListener("click", async () => {
      const val = card.dataset.pickVal;
      const cb = state.pickerState.onSelect;
      closeCatalogPicker();
      if (cb) await cb(val);
    });
  });
}

document.getElementById("btn-picker-close").addEventListener("click", closeCatalogPicker);
document.getElementById("btn-picker-clear").addEventListener("click", async () => {
  const cb = state.pickerState.onSelect;
  closeCatalogPicker();
  if (cb) await cb("");
});
document.getElementById("species-picker-modal").addEventListener("click", (e) => {
  if (e.target.id === "species-picker-modal") closeCatalogPicker();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && document.getElementById("species-picker-modal").style.display === "flex") {
    closeCatalogPicker();
  }
});
document.getElementById("btn-picker-search").addEventListener("click", searchCatalogPicker);
document.getElementById("picker-q").addEventListener("input", () => {
  clearTimeout(pickerTimer);
  pickerTimer = setTimeout(searchCatalogPicker, 160);
});
document.getElementById("picker-q").addEventListener("keydown", (e) => { if (e.key === "Enter") searchCatalogPicker(); });
document.getElementById("picker-type").addEventListener("change", searchCatalogPicker);
document.getElementById("picker-cat").addEventListener("change", searchCatalogPicker);
document.getElementById("picker-extra-toggle").addEventListener("change", searchCatalogPicker);

// --- 2V2 BATTLE STAGE & BENCH RENDERER ---
function detectStageClasses(board) {
  const cls = ["battle-stage"];
  const wStr = (board.weather || []).join(" ").toLowerCase();
  if (wStr.includes("sun") || wStr.includes("desolate")) cls.push("weather-sun");
  else if (wStr.includes("rain") || wStr.includes("primordial")) cls.push("weather-rain");
  else if (wStr.includes("sand")) cls.push("weather-sand");
  else if (wStr.includes("snow") || wStr.includes("hail")) cls.push("weather-snow");

  const fStr = (board.fields || []).join(" ").toLowerCase();
  if (fStr.includes("electric")) cls.push("terrain-electric");
  else if (fStr.includes("grassy")) cls.push("terrain-grassy");
  else if (fStr.includes("psychic")) cls.push("terrain-psychic");
  else if (fStr.includes("misty")) cls.push("terrain-misty");
  if (fStr.includes("trick")) cls.push("trick-room");
  return cls.join(" ");
}

function renderPokeballStrip(alive, total, revealedCount) {
  const dots = [];
  const fainted = Math.max(0, total - alive);
  const seenAlive = Math.max(0, Math.min(alive, (revealedCount ?? alive) - fainted));
  const unseenAlive = Math.max(0, alive - seenAlive);
  for (let i = 0; i < seenAlive; i++) dots.push(`<span class="pb-dot alive" title="${L("存活已现", "Alive Revealed")}"></span>`);
  for (let i = 0; i < unseenAlive; i++) dots.push(`<span class="pb-dot unseen" title="${L("未现后排", "Hidden Back")}"></span>`);
  for (let i = 0; i < fainted; i++) dots.push(`<span class="pb-dot fainted" title="${L("濒死", "Fainted")}"></span>`);
  return `<span class="pokeball-strip">${dots.join("")}</span>`;
}

function renderBoardHtml(analysis) {
  const board = analysis.board;
  if (!board) return "";

  if (board.teampreview) {
    const mkSide = (mons, title, isOpp) => `
      <div class="mon-card ${isOpp ? "opp" : ""}" style="border-left-width:4px;">
        <div class="mon-head"><span>${escHtml(title)}</span></div>
        ${mons.map((m, i) => `
          <div style="padding:5px 0;border-bottom:1px solid #334155;display:flex;align-items:center;gap:8px;">
            ${renderSprite(m.species, { size: 36, types: m.types, flip: !isOpp })}
            <div style="flex:1;min-width:0;">
              <b>${m.selected_in_teampreview ? "★ " : ""}${i + 1}. ${escHtml(fmtPair(m.species_zh, m.species))}</b>
              ${m.tera_type ? `<span class="tag-chip purple">${L("太晶", "Tera")}:${escHtml(fmtPair(m.tera_type_zh, m.tera_type))}</span>` : ""}
              <div class="mon-meta">${(state.lang === "en" ? m.moves : (m.moves_zh?.length ? m.moves_zh : m.moves)).join(" · ") || L("未知 (CTS)", "Hidden (CTS)")}</div>
            </div>
          </div>
        `).join("")}
      </div>
    `;
    return `<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
      ${mkSide(board.my_team, L("己方 6 只选出阵容 (P1)", "Own 6 Roster (P1)"), false)}
      ${mkSide(board.opp_team, `${L("对手 6 只阵容 (P2)", "Opponent 6 Roster (P2)")} · ${analysis.is_ots_mode === false ? L("CTS闭表", "CTS") : L("OTS公开", "OTS")}`, true)}
    </div>`;
  }

  const mkStageMon = (m, slotLbl, isOpp) => {
    if (!m) {
      return `<div class="stage-mon ${isOpp ? "opp" : ""}"><div class="stage-mon-info"><div class="mon-meta">${slotLbl}: ${L("空位", "Empty")}</div></div></div>`;
    }
    const pct = Math.round((m.fainted ? 0 : m.hp_fraction) * 100);
    const isMegaMon = Boolean(m.is_mega) || /mega/i.test(String(m.species || ""));
    const megaChip = isMegaMon ? `<span class="tag-chip purple">🧬 ${L("超级进化", "Mega")}</span>` : "";
    const tera = (!isMegaMon && m.tera_type && board.gimmick_mode !== "mega")
      ? `<span class="tag-chip ${m.is_terastallized ? "purple" : ""}">${m.is_terastallized ? L("✦太晶:", "✦Tera:") : L("太晶:", "Tera:")}${escHtml(fmtPair(m.tera_type_zh, m.tera_type))}</span>`
      : "";
    const statusChip = m.status ? `<span class="tag-chip amber">${escHtml(state.lang === "en" ? m.status : (m.status_zh || m.status))}</span>` : "";
    const boosts = Object.entries(m.boosts || {}).map(([k, v]) => `${STAT_LABELS[k]?.[state.lang] || k}${v > 0 ? "+" : ""}${v}`).join(" ");
    const item = m.item ? `@${fmtPair(m.item_zh, m.item)}` : "";
    const ab = m.ability ? fmtPair(m.ability_zh, m.ability) : "";
    const sprite = renderSprite(m.species, {
      size: 62, flip: !isOpp, fainted: m.fainted, isTera: m.is_terastallized, teraType: m.tera_type, types: m.types,
    });
    const mvsShow = state.lang === "en" ? (m.moves || []) : (m.moves_zh?.length ? m.moves_zh : (m.moves || []));
    return `
      <div class="stage-mon ${isOpp ? "opp" : ""} ${m.is_terastallized ? "tera-active" : ""}" title="${escHtml(fmtPair(m.species_zh, m.species) + " | " + mvsShow.join(", "))}">
        ${sprite}
        <div class="stage-mon-info">
          <div class="stage-mon-head">
            <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${slotLbl} · ${escHtml(fmtPair(m.species_zh, m.species))}</span>
            <span style="color:${hpColor(pct / 100)};">${pct}%</span>
          </div>
          <div class="hp-track"><div class="hp-fill" style="width:${pct}%;background:${hpColor(pct / 100)};"></div></div>
          <div style="margin-bottom:2px;">${megaChip}${tera}${statusChip}${boosts ? `<span class="tag-chip">${escHtml(boosts)}</span>` : ""}</div>
          <div class="mon-meta">${escHtml((state.lang === "en" ? m.types : (m.types_zh || m.types)).join("/") + (item ? ` | ${item}` : "") + (ab ? ` | ${ab}` : ""))}</div>
        </div>
      </div>
    `;
  };

  const envPills = [
    ...(state.lang === "en" ? board.weather : (board.weather_zh || board.weather)),
    ...(state.lang === "en" ? board.fields : (board.fields_zh || board.fields)),
  ];
  const mySc = (state.lang === "en" ? board.my_side_conditions : (board.my_side_conditions_zh || board.my_side_conditions)) || [];
  const oppSc = (state.lang === "en" ? board.opp_side_conditions : (board.opp_side_conditions_zh || board.opp_side_conditions)) || [];
  const oppRevCount = (board.opp_team || []).filter((m) => m.revealed).length;

  const myActiveKeys = new Set((board.my_active || []).filter(Boolean).map((m) => (m.base_species || m.species).toLowerCase()));
  const oppActiveKeys = new Set((board.opp_active || []).filter(Boolean).map((m) => (m.base_species || m.species).toLowerCase()));
  const myBenchMons = (board.my_team || []).filter((m, idx) =>
    (m.selected_in_teampreview || idx < 4) && !myActiveKeys.has((m.base_species || m.species).toLowerCase())
  ).slice(0, 2);
  const oppBenchMons = (board.opp_team || []).filter((m) =>
    !oppActiveKeys.has((m.base_species || m.species).toLowerCase())
  ).slice(0, 4);

  const mkBenchChip = (m, isOpp) => {
    const isHidden = isOpp && !m.revealed && !m.fainted;
    const pct = m.fainted ? 0 : Math.round((m.hp_fraction ?? 1) * 100);
    const stTxt = m.status ? (state.lang === "en" ? m.status : (m.status_zh || m.status)) : "";
    return `
      <div class="bench-mon-chip ${m.fainted ? "fainted" : ""} ${isHidden ? "hidden-mon" : ""}">
        ${renderSprite(m.species, { size: 28, fainted: m.fainted, isTera: m.is_terastallized, teraType: m.tera_type })}
        <div>
          <div style="font-weight:700;">${escHtml(fmtPair(m.species_zh, m.species))}</div>
          <div class="mon-meta">
            ${m.fainted ? `<span style="color:#f87171;">${L("濒死", "FNT")}</span>` : (isHidden ? L("未现后排", "Hidden") : `<span style="color:${hpColor(pct / 100)};">${pct}%</span>`)}
            ${stTxt ? ` · <span style="color:#fde68a;">${escHtml(stTxt)}</span>` : ""}
            ${m.is_terastallized ? ` · ✦${escHtml(fmtPair(m.tera_type_zh, m.tera_type))}` : ""}
          </div>
        </div>
      </div>
    `;
  };

  const isMegaMode = board.gimmick_mode === "mega";
  const broughtCap = Math.max(4, Number(board.my_alive_count || 0), Number(board.opp_alive_estimate || 0));
  const oppGimmickBadge = isMegaMode
    ? `<span class="tag-chip ${board.opp_used_mega ? "" : "purple"}">🧬 ${board.opp_used_mega ? L("敌Mega已交 (限1次)", "P2 Mega Used (1/1)") : L("敌Mega可用 (1次)", "P2 Mega Ready (1/1)")}</span>`
    : `<span class="tag-chip">${board.opp_used_tera ? L("敌太晶已交", "P2 Tera Used") : L("敌太晶可用", "P2 Tera Ready")}</span>`;
  const myGimmickBadge = isMegaMode
    ? `<span class="tag-chip ${board.my_used_mega ? "" : "purple"}">🧬 ${board.my_used_mega ? L("己Mega已交 (限1次)", "P1 Mega Used (1/1)") : L("己Mega可用 (1次)", "P1 Mega Ready (1/1)")}</span>`
    : `<span class="tag-chip">${board.my_used_tera ? L("己太晶已交", "P1 Tera Used") : L("己太晶可用", "P1 Tera Ready")}</span>`;

  return `
    <div class="${detectStageClasses(board)}">
      <div class="stage-env-bar">
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span class="tag-chip red">${L(`对手 P2 存活 ${board.opp_alive_estimate}/${broughtCap}`, `P2 Alive ${board.opp_alive_estimate}/${broughtCap}`)}</span>
          ${renderPokeballStrip(board.opp_alive_estimate, broughtCap, oppRevCount)}
          ${oppGimmickBadge}
          ${oppSc.map((s) => `<span class="tag-chip amber">${L("敌:", "P2:")}${escHtml(s)}</span>`).join("")}
        </div>
        <div>
          ${envPills.length ? envPills.map((p) => `<span class="tag-chip purple">✦ ${escHtml(p)}</span>`).join("") : `<span class="mon-meta">${L("常规场地", "Normal Field")}</span>`}
          <span class="tag-chip ${analysis.is_ots_mode === false ? "amber" : "blue"}">${analysis.is_ots_mode === false ? L("CTS 闭表", "CTS") : L("OTS 公开", "OTS")}</span>
        </div>
      </div>

      <div class="stage-row opp-row">
        ${mkStageMon(board.opp_active[0], L("敌左", "P2 L"), true)}
        ${mkStageMon(board.opp_active[1], L("敌右", "P2 R"), true)}
      </div>

      <div class="stage-divider">
        <span>⚔️ ${L(`第 ${board.turn} 回合 · 2v2 双打战场`, `TURN ${board.turn} · 2v2 DOUBLES STAGE`)}</span>
      </div>

      <div class="stage-row my-row">
        ${mkStageMon(board.my_active[0], L("己左", "P1 L"), false)}
        ${mkStageMon(board.my_active[1], L("己右", "P1 R"), false)}
      </div>

      <div class="stage-bench-row">
        <div class="bench-strip-box">
          <div class="mon-meta" style="color:#93c5fd;font-weight:700;">🔵 ${L("己方后备席", "P1 Bench")}</div>
          <div class="bench-chips">
            ${myBenchMons.length ? myBenchMons.map((m) => mkBenchChip(m, false)).join("") : `<span class="mon-meta">${L("无后备", "Empty")}</span>`}
          </div>
        </div>
        <div class="bench-strip-box">
          <div class="mon-meta" style="color:#fca5a5;font-weight:700;">🔴 ${L("对手后备席 / 候选", "P2 Bench / Candidates")}</div>
          <div class="bench-chips">
            ${oppBenchMons.length ? oppBenchMons.map((m) => mkBenchChip(m, true)).join("") : `<span class="mon-meta">${L("无后备", "Empty")}</span>`}
          </div>
        </div>
      </div>

      <div class="stage-env-bar" style="margin-top:8px;margin-bottom:0;">
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span class="tag-chip blue">${L(`己方 P1 存活 ${board.my_alive_count}/${broughtCap}`, `P1 Alive ${board.my_alive_count}/${broughtCap}`)}</span>
          ${renderPokeballStrip(board.my_alive_count, broughtCap, broughtCap)}
          ${myGimmickBadge}
          ${mySc.map((s) => `<span class="tag-chip green">${L("己:", "P1:")}${escHtml(s)}</span>`).join("")}
        </div>
        <div class="mon-meta">
          ${(analysis.opp_brought_belief || []).filter((b) => !b.revealed && !b.eliminated).slice(0, 3).map((b) =>
            `${L("后排推测:", "Back Belief:")}${fmtPair(b.species_zh, b.species)}(${Math.round(b.brought_prob * 100)}%)`
          ).join(" · ")}
        </div>
      </div>
    </div>
  `;
}

// --- RECOMMENDATIONS, REASONING, IESDS MATRIX & PV ---
function renderRecsHtml(analysis, clickable = false) {
  const recs = analysis.recommendations || [];
  if (!recs.length) return `<div style="color:var(--muted);">${analysis.finished ? L("🏁 对局已结束", "🏁 Battle Finished") : L("暂无候选推荐", "No candidates")}</div>`;

  const decorated = recs.map((r, idx) => ({ r, idx }));
  const visible = state.iesdsOnly ? decorated.filter((x) => !x.r.is_dominated) : decorated;
  const displayList = visible.length ? visible : decorated;

  return displayList.map(({ r, idx }) => {
    const label = state.lang === "en" ? (r.short_label_en || r.description_en) : (r.short_label_zh || r.description_zh);
    const nashPct = Math.round((r.nash_prob || 0) * 100);
    const badges = `
      ${r.is_nash_best ? `<span class="badge nash">${L("Nash均衡", "Nash")} ${nashPct}%</span>` : (nashPct >= 5 ? `<span class="badge nash">Nash ${nashPct}%</span>` : "")}
      ${r.is_best_ev ? `<span class="badge ev">${L("最优EV", "Best EV")}</span>` : ""}
      ${r.is_chosen ? `<span class="badge pol">${L("RL首选", "RL Top")}</span>` : ""}
      ${r.is_heuristic_best ? `<span class="badge heur">${L("启发式", "Heur")}</span>` : ""}
      ${r.is_dominated ? `<span class="badge dom">${L("严格劣势", "Dom")} ≺#${(r.dominated_by ?? 0) + 1}</span>` : ""}
    `;
    const evCls = r.expected_outcome_score >= 0 ? "val-pos" : "val-neg";
    const mmVal = r.maxmin_value ?? r.worst_case_score;
    return `
      <div class="rec-item ${r.is_nash_best ? "nash-best" : (r.is_best_ev ? "best-ev" : "")} ${r.is_dominated ? "dominated-row" : ""}"
           ${clickable ? `data-rec-a0="${r.action[0]}" data-rec-a1="${r.action[1]}"` : ""}>
        <div><b>#${idx + 1}</b> ${badges}<span>${escHtml(label)}</span></div>
        <div style="text-align:right;white-space:nowrap;">
          <div style="color:var(--cyan);font-weight:700;">RL ${(r.policy_prob * 100).toFixed(1)}%</div>
          <div class="${evCls}">EV ${r.expected_outcome_score >= 0 ? "+" : ""}${r.expected_outcome_score.toFixed(2)}</div>
          <div class="mon-meta">MaxMin ${mmVal >= 0 ? "+" : ""}${mmVal.toFixed(2)} | CVaR ${(r.cvar_20_score ?? r.worst_case_score).toFixed(2)}</div>
        </div>
      </div>
    `;
  }).join("");
}

function renderGameTheorySummary(gt, containerId) {
  const el = document.getElementById(containerId);
  if (!el) return;
  if (!gt) { el.style.display = "none"; return; }
  const elimR = (gt.eliminated_rows || []).length;
  const elimC = (gt.eliminated_cols || []).length;
  const gv = Number(gt.game_value || 0);
  const gvCls = gv >= 0 ? "val-pos" : "val-neg";
  el.style.display = "flex";
  el.innerHTML = `
    <span>⚖️ <b>${L(`${gt.lookahead_depth || 1}步零和纳什均衡值 v*`, `${gt.lookahead_depth || 1}-Ply Zero-Sum Nash v*`)}</b> = <span class="${gvCls}">${gv >= 0 ? "+" : ""}${gv.toFixed(2)}</span></span>
    <span>🧹 <b>${L("IESDS 剔除", "IESDS Pruned")}</b>: ${L(`我方 ${elimR} 项 / 对手 ${elimC} 项`, `P1 ${elimR} / P2 ${elimC}`)}</span>
    <span class="mon-meta">${L("保留理性核心", "Rational Core")}: ${(gt.surviving_rows || []).length} × ${(gt.surviving_cols || []).length}</span>
  `;
}

function renderHeatmapHtml(analysis) {
  const recs = analysis.recommendations || [];
  const opps = analysis.opp_responses || [];
  const gt = analysis.game_theory;
  if (!recs.length || !opps.length) return `<div style="color:var(--muted);">${L("暂无推演收益矩阵", "No payoff matrix available")}</div>`;

  const elimRowMap = {};
  const elimColMap = {};
  (gt?.eliminated_rows || []).forEach((e) => { elimRowMap[e.index] = e; });
  (gt?.eliminated_cols || []).forEach((e) => { elimColMap[e.index] = e; });

  const rowIndices = (state.iesdsOnly && gt?.surviving_rows?.length) ? gt.surviving_rows : recs.map((_, i) => i);
  const colIndices = (state.iesdsOnly && gt?.surviving_cols?.length) ? gt.surviving_cols : opps.map((_, i) => i);

  let html = `<div class="heatmap-scroll"><table class="heatmap"><thead><tr><th style="min-width:145px;text-align:left;">${L("我方候选 (Nash p* / MaxMin)", "Own Options (Nash p* / MaxMin)")}</th>`;
  colIndices.forEach((ci) => {
    const o = opps[ci];
    if (!o) return;
    const lbl = state.lang === "en" ? (o.short_label_en || o.short_label) : (o.short_label_zh || o.short_label);
    const qNash = gt?.col_nash_probs?.[ci] ?? 0;
    const isDomC = ci in elimColMap;
    html += `<th class="${isDomC ? "dom-col" : ""}">
      ${escHtml(lbl)}
      <div style="font-weight:600;color:var(--cyan);">${L("先验", "Prior")} ${Math.round(o.prob * 100)}% · <span style="color:#c4b5fd;">Nash ${Math.round(qNash * 100)}%</span></div>
      ${isDomC ? `<div class="badge dom">${L("严格劣势", "Dom")} ≺#${elimColMap[ci].dominated_by + 1}</div>` : ""}
    </th>`;
  });
  html += `</tr></thead><tbody>`;

  rowIndices.forEach((ri) => {
    const r = recs[ri];
    if (!r) return;
    const byIdx = {};
    (r.outcomes_vs_opp || []).forEach((b) => { byIdx[b.opp_response_idx] = b; });
    const isDomR = ri in elimRowMap;
    const shortLbl = state.lang === "en" ? (r.short_label_en || r.short_label) : (r.short_label_zh || r.short_label);
    const pNash = gt?.row_nash_probs?.[ri] ?? 0;
    const mm = gt?.row_maxmin_values?.[ri] ?? r.worst_case_score;
    html += `<tr class="${isDomR ? "dom-row" : ""}">
      <td style="text-align:left;font-weight:700;">
        <div>${r.is_nash_best ? "⚖️ " : (r.is_best_ev ? "◆ " : "")}#${ri + 1} ${escHtml(shortLbl)}</div>
        <div class="mon-meta">Nash <b style="color:#c4b5fd;">${Math.round(pNash * 100)}%</b> · MaxMin ${mm >= 0 ? "+" : ""}${mm.toFixed(2)} ${isDomR ? `<span class="badge dom">≺#${elimRowMap[ri].dominated_by + 1}</span>` : ""}</div>
      </td>`;
    colIndices.forEach((ci) => {
      const br = byIdx[ci];
      const isDomC = ci in elimColMap;
      if (!br) { html += `<td>-</td>`; return; }
      const sum = state.lang === "en" ? (br.summary_en || br.summary) : (br.summary_zh || br.summary);
      const rngNote = state.lang === "en" ? (br.rng_note_en || "") : (br.rng_note_zh || "");
      html += `<td class="${isDomC ? "dom-col" : ""}" style="background:${heatBg(br.net_advantage)};" title="${escHtml(rngNote)}">
        <b>${br.net_advantage >= 0 ? "+" : ""}${br.net_advantage.toFixed(2)}</b><br/>
        <span style="font-size:10px;">${escHtml(sum)}</span>
        ${rngNote ? `<div style="font-size:9.5px;color:#e2e8f0;opacity:0.88;margin-top:2px;">🎲 ${escHtml(rngNote)}</div>` : ""}
      </td>`;
    });
    html += `</tr>`;
  });
  html += `</tbody></table></div>`;
  return html;
}

function renderPvHtml(analysis) {
  const pvLines = analysis.game_theory?.pv_lines || [];
  if (!pvLines.length) return "";
  const recs = analysis.recommendations || [];
  return `
    <div class="pv-box">
      <div style="font-weight:700;color:var(--cyan);margin-bottom:5px;">🔮 ${L(`多步 Max-Min / Nash 博弈推演路径 (${analysis.game_theory.lookahead_depth} 回合前瞻)`, `Multi-Step Max-Min / Nash Principal Variation (${analysis.game_theory.lookahead_depth}-Ply)`)}</div>
      ${pvLines.map((pv) => {
        const cand = recs[pv.root_candidate_idx];
        const cname = cand ? (state.lang === "en" ? (cand.short_label_en || cand.short_label) : (cand.short_label_zh || cand.short_label)) : `#${pv.root_candidate_idx + 1}`;
        const steps = state.lang === "en" ? pv.steps_en : pv.steps_zh;
        return `
          <div class="pv-line">
            <div><b>${L("候选", "Option")} #${pv.root_candidate_idx + 1} (${escHtml(cname)})</b>
              <span class="tag-chip purple">Nash EV ${pv.nash_value >= 0 ? "+" : ""}${pv.nash_value.toFixed(2)}</span>
              <span class="tag-chip">${L("保底", "MaxMin")} ${pv.maxmin_value >= 0 ? "+" : ""}${pv.maxmin_value.toFixed(2)}</span>
            </div>
            ${steps.map((s) => `<div class="mon-meta" style="padding-left:10px;">↳ ${escHtml(s)}</div>`).join("")}
          </div>
        `;
      }).join("")}
    </div>
  `;
}

function renderReasoningHtml(analysis) {
  const reas = analysis?.reasoning;
  if (!reas) return `<div style="color:var(--muted);">${T("reasoning_empty")}</div>`;
  const isEn = state.lang === "en";
  const steps = (isEn ? reas.reasoning_steps_en : reas.reasoning_steps_zh) || [];
  const speeds = (isEn ? reas.speed_analysis_en : reas.speed_analysis_zh) || [];
  const rngFc = (isEn ? reas.rng_forecast_en : reas.rng_forecast_zh) || [];
  const vMean = Number(analysis.value_estimate || 0);
  const vStd = Number(analysis.value_std || 0);
  const vCvar = Number(analysis.value_cvar_20 || 0);
  const vTop = Number(analysis.value_top_20 || 0);
  const ent = Number(analysis.joint_entropy || 0);

  return `
    <div class="reasoning-panel">
      <div class="reasoning-metrics">
        <span class="tag-chip blue">Critic V=${vMean >= 0 ? "+" : ""}${vMean.toFixed(2)}</span>
        <span class="tag-chip">${L("波动", "Std")} σ_V=${vStd.toFixed(2)}</span>
        <span class="tag-chip amber">${L("下尾", "Tail")} CVaR20=${vCvar >= 0 ? "+" : ""}${vCvar.toFixed(2)}</span>
        <span class="tag-chip green">${L("上尾", "Upside")} Top20=${vTop >= 0 ? "+" : ""}${vTop.toFixed(2)}</span>
        <span class="tag-chip purple">${L("策略熵", "Entropy")} H=${ent.toFixed(2)}</span>
      </div>
      ${steps.length ? `<ul class="reasoning-steps-list">${steps.map((s) => `<li>${escHtml(s)}</li>`).join("")}</ul>` : ""}
      <div class="reasoning-subgrid">
        <div class="reasoning-subcard">
          <div style="font-weight:700;color:var(--cyan);">⚡ ${L("速度线与隐藏努力值先手率", "Speed Order & Hidden-EV P(outspeed)")}</div>
          ${speeds.length ? `<ul>${speeds.map((s) => `<li>${escHtml(s)}</li>`).join("")}</ul>` : `<div class="mon-meta" style="margin-top:4px;">${L("当前阶段无直接速度对位", "No direct speed matchup in this phase")}</div>`}
        </div>
        <div class="reasoning-subcard">
          <div style="font-weight:700;color:#fde68a;">🎲 ${L("本回合潜在随机数 (RNG) 风险", "Pre-Turn Stochastic RNG Risks")}</div>
          ${rngFc.length ? `<ul>${rngFc.map((s) => `<li>${escHtml(s)}</li>`).join("")}</ul>` : `<div class="mon-meta" style="margin-top:4px;">${L("主要招式必中，核心波动为 16 段伤害乱数与 1/24 暴击率", "Core moves 100% accurate; primary variance from 16 damage rolls & 1/24 crits")}</div>`}
        </div>
      </div>
    </div>
  `;
}

function renderAuditHtml(analysis) {
  const aud = analysis.audit;
  if (!aud) return "";
  const notes = state.lang === "en" && aud.rationale_notes_en?.length ? aud.rationale_notes_en : (aud.rationale_notes || []);
  return `
    <div style="background:var(--card-2);border:1px solid var(--border);border-radius:7px;padding:8px 10px;font-size:12px;">
      <b>${L("决策诊断:", "Decision Audit:")}</b> <span class="tag-chip">${escHtml(aud.tag)}</span>
      <span class="mon-meta">Regret=${aud.regret_vs_best_ev.toFixed(2)} | Risk=${aud.risk_level} | σ_V=${(analysis.value_std || 0).toFixed(2)} | H=${(analysis.joint_entropy || 0).toFixed(2)}</span>
      <ul style="margin:6px 0 0 16px;padding:0;color:#cbd5e1;">
        ${notes.map((n) => `<li>${escHtml(n)}</li>`).join("")}
      </ul>
    </div>
  `;
}

function renderWinCurveSvg(curve) {
  if (!curve || curve.length < 2) return "";
  const w = 460, h = 76, pad = 10;
  const pts = curve.map((c, i) => {
    const x = pad + (i / Math.max(1, curve.length - 1)) * (w - 2 * pad);
    const y = h - pad - (c.win_prob / 100) * (h - 2 * pad);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  return `
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:70px;background:var(--card-2);border:1px solid var(--border);border-radius:6px;">
      <line x1="${pad}" y1="${h / 2}" x2="${w - pad}" y2="${h / 2}" stroke="#475569" stroke-dasharray="4 3" />
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="${pts}" />
    </svg>
  `;
}

// --- SPLIT TWO-COLUMN TURN BATTLE FEED (P1 vs P2 + EXACT RNG AUDIT + COLLAPSE/EXPAND + REWIND) ---
function renderRngDetailsHtml(f, isEn) {
  const details = f.rng_details || [];
  if (details.length) {
    return `
      <div class="rng-detail-list">
        ${details.map((d) => {
          const txt = isEn ? (d.text_en || d.text_zh) : (d.text_zh || d.text_en);
          const badge = isEn ? (d.badge_en || d.badge_zh) : (d.badge_zh || d.badge_en);
          const sevCls = `sev-${d.severity || "amber"}`;
          let meterHtml = "";
          if (d.kind === "damage_roll" && typeof d.roll_pct === "number") {
            const posPct = Math.max(0, Math.min(100, ((d.roll_pct - 85) / 15) * 100));
            meterHtml = `
              <div class="rng-roll-meter-wrap">
                <span>85%</span>
                <div class="rng-roll-track" title="${L(`乱数档位 ${d.roll_pct}% (第 ${d.roll_slot}/16 档)`, `Damage Roll ${d.roll_pct}% (#${d.roll_slot}/16)`)}">
                  <div class="rng-roll-marker" style="left:${posPct.toFixed(1)}%;"></div>
                </div>
                <span>100%</span>
                <b style="color:#f8fafc;">${d.roll_pct}% (${L(`第${d.roll_slot}/16档`, `#${d.roll_slot}/16`)})</b>
              </div>
            `;
          }
          return `
            <div class="rng-detail-row ${sevCls}">
              <div>${badge ? `<span class="tag-chip ${d.severity === "muted" ? "" : d.severity}" style="margin-right:4px;">${escHtml(badge)}</span>` : ""}${escHtml(txt)}</div>
              ${meterHtml}
            </div>
          `;
        }).join("")}
      </div>
    `;
  }
  const rngEvents = (isEn ? f.rng_events_en : f.rng_events_zh) || [];
  if (!rngEvents.length) return "";
  return `<ul class="turn-ev-list" style="color:#fef3c7;border-top-color:rgba(250,204,21,0.25);">${rngEvents.map((e) => `<li>${escHtml(e)}</li>`).join("")}</ul>`;
}

function _feedHasNotableRng(f) {
  const c = f.rng_counts || {};
  if ((c.crit || 0) > 0 || (c.miss || 0) > 0 || (c.cant || 0) > 0 || (c.secondary || 0) > 0 || (c.protect_fail || 0) > 0 || (c.speed_tie || 0) > 0) {
    return true;
  }
  return (f.rng_details || []).some((d) => d.severity === "red" || d.severity === "amber" || d.kind === "crit" || d.kind === "speed_tie");
}

function _filterTurnFeed(feed) {
  const list = feed || [];
  if (state.feedFilter === "rng") return list.filter(_feedHasNotableRng);
  if (state.feedFilter === "key") {
    return list.filter((f) => {
      const dWp = Math.abs((f.win_prob_after || 0.5) - (f.win_prob_before || 0.5));
      return Number(f.regret || 0) >= 0.25 || dWp >= 0.12 || ["Blunder", "Suboptimal", "Risky"].includes(f.tag);
    });
  }
  return list;
}

function renderTurnFeedNav(feed) {
  const nav = document.getElementById("sim-turn-nav");
  const badge = document.getElementById("sim-feed-count-badge");
  const full = feed || [];
  const maxTurn = full.reduce((acc, f) => Math.max(acc, Number(f.turn || 0)), 0);
  if (badge) {
    badge.textContent = full.length
      ? L(`共 ${full.length} 步 · Turn 1–${maxTurn}`, `${full.length} steps · T1–T${maxTurn}`)
      : "0";
  }
  if (!nav) return;
  if (!full.length) {
    nav.style.display = "none";
    nav.innerHTML = "";
    return;
  }
  const tagMap = { Optimal: "green", Good: "blue", Creative: "purple", Risky: "amber", Suboptimal: "amber", Blunder: "red" };
  nav.style.display = "flex";
  nav.innerHTML = full.map((f) => {
    const tCol = tagMap[f.tag] || "blue";
    const lbl = f.phase === "teampreview_leads"
      ? "TP1"
      : (f.phase === "teampreview_back" ? "TP2" : (f.phase === "force_switch" ? `T${f.turn}*` : `T${f.turn}`));
    const hasRng = _feedHasNotableRng(f);
    return `<button type="button" class="turn-nav-pill tag-${tCol} ${hasRng ? "has-rng" : ""}" data-nav-step="${f.step}" title="Step #${f.step} · Turn ${f.turn} (${escHtml(f.tag)})">${lbl}</button>`;
  }).join("");

  nav.querySelectorAll("[data-nav-step]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const stepKey = btn.dataset.navStep;
      // If currently filtered out, reset filter to All so target turn is always reachable
      if (state.feedFilter !== "all") {
        state.feedFilter = "all";
        const flt = document.getElementById("sim-feed-filter");
        if (flt) flt.value = "all";
      }
      state.turnCollapsedMap[stepKey] = false;
      refreshTurnFeedUi();
      const card = document.querySelector(`#sim-turn-feed .turn-card[data-turn-step="${stepKey}"]`);
      if (card) {
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
        card.classList.add("flash-focus");
        setTimeout(() => card.classList.remove("flash-focus"), 1100);
      }
    });
  });
}

function renderSplitTurnFeed(feed) {
  if (!feed || !feed.length) return `<div style="color:var(--muted);padding:10px;">${T("sim_feed_empty")}</div>`;
  const filtered = _filterTurnFeed(feed);
  if (!filtered.length) {
    return `<div style="color:var(--muted);padding:10px;">${L("当前筛选条件下无匹配回合（请切换回「全部回合」或点击上方回合导航跳转）", "No turns match current filter (switch back to All Turns or click a turn pill above)")}</div>`;
  }
  const ordered = state.feedOrder === "asc" ? [...filtered] : [...filtered].reverse();
  const newestStep = String(feed[feed.length - 1].step);
  const isEn = state.lang === "en";
  return ordered.map((f) => {
    const stepKey = String(f.step);
    // Keep newest turn expanded by default; respect explicit user collapse/expand toggles
    const isCollapsed = stepKey in state.turnCollapsedMap ? Boolean(state.turnCollapsedMap[stepKey]) : (stepKey !== newestStep);
    const tagCol = { Optimal: "green", Good: "blue", Creative: "purple", Risky: "amber", Suboptimal: "amber", Blunder: "red" }[f.tag] || "";
    const wpBefore = Math.round((f.win_prob_before || 0.5) * 100);
    const wpAfter = Math.round((f.win_prob_after || 0.5) * 100);
    const wpDelta = wpAfter - wpBefore;
    const myEvs = (isEn ? f.my_events_en : f.my_events_zh) || [];
    const oppEvs = (isEn ? f.opp_events_en : f.opp_events_zh) || [];
    const fldEvs = (isEn ? f.field_events_en : f.field_events_zh) || [];
    const myS0 = isEn ? (f.my_slot0_en || f.action_en) : (f.my_slot0_zh || f.action_zh);
    const myS1 = isEn ? (f.my_slot1_en || "") : (f.my_slot1_zh || "");
    const oppS0 = isEn ? (f.opp_slot0_en || f.opp_action_en || "-") : (f.opp_slot0_zh || f.opp_action_zh || "-");
    const oppS1 = isEn ? (f.opp_slot1_en || "") : (f.opp_slot1_zh || "");
    const myStrat = isEn ? (f.my_strategy_en || "") : (f.my_strategy_zh || "");
    const oppStrat = isEn ? (f.opp_strategy_en || "") : (f.opp_strategy_zh || "");
    const rngSummary = isEn ? (f.rng_summary_en || "") : (f.rng_summary_zh || "");
    const rngDetailsHtml = renderRngDetailsHtml(f, isEn);
    const actionOrder = (isEn ? f.action_order_en : f.action_order_zh) || [];
    const hasNotableRng = (f.rng_details && f.rng_details.length > 0) || ((f.rng_events_zh || []).length > 0);
    const stepIdx = typeof f.step_index === "number" ? f.step_index : (Number(f.step) - 1);
    const canRewind = f.can_rewind !== false && Boolean(state.simSessionId);
    const previewLine = `🔵 ${myS0}${myS1 ? ` | ${myS1}` : ""}   ⚡   🔴 ${oppS0}${oppS1 ? ` | ${oppS1}` : ""}${rngSummary ? `   ·   ${rngSummary}` : ""}`;

    return `
      <div class="turn-card ${isCollapsed ? "collapsed" : ""}" data-turn-step="${stepKey}">
        <div class="turn-card-hdr">
          <div class="turn-card-hdr-left">
            <button type="button" class="turn-toggle-btn" data-toggle-step="${stepKey}">
              ${isCollapsed ? T("btn_turn_expand") : T("btn_turn_collapse")}
            </button>
            <b>Step #${f.step} · Turn ${f.turn}</b>
            <span class="tag-chip ${tagCol}">${escHtml(f.tag)}</span>
            <span class="mon-meta">Regret=${Number(f.regret || 0).toFixed(2)}</span>
          </div>
          <div class="turn-card-hdr-right">
            <span class="mon-meta">
              ${L("胜率", "Win")} ${wpBefore}% → <b style="color:${wpDelta >= 0 ? "#4ade80" : "#f87171"};">${wpAfter}% (${wpDelta >= 0 ? "+" : ""}${wpDelta}%)</b>
            </span>
            ${canRewind ? `<button type="button" class="turn-rewind-btn" data-rewind-idx="${stepIdx}" title="${L(`回溯到 Step #${f.step} (Turn ${f.turn}) 决策前重新选择`, `Rewind to before Step #${f.step} (Turn ${f.turn}) to pick a different move`)}">${T("btn_rewind_turn")}</button>` : ""}
          </div>
        </div>
        <div class="turn-collapsed-preview">${escHtml(previewLine)}</div>
        <div class="turn-card-body">
          <div class="turn-card-cols">
            <div class="turn-side my-side">
              <div class="turn-side-hdr">
                <span style="color:#60a5fa;">🔵 ${L("己方 P1 出招", "P1 Actions")}</span>
                ${myStrat ? `<span class="tag-chip blue">${escHtml(myStrat)}</span>` : ""}
              </div>
              <div class="turn-move-line">${escHtml(myS0)}</div>
              ${myS1 ? `<div class="turn-move-line">${escHtml(myS1)}</div>` : ""}
              ${myEvs.length ? `<ul class="turn-ev-list">${myEvs.map((e) => `<li>${escHtml(e)}</li>`).join("")}</ul>` : ""}
            </div>
            <div class="turn-side opp-side">
              <div class="turn-side-hdr">
                <span style="color:#f87171;">🔴 ${L("对手 P2 出招与策略", "P2 Actions & Strategy")}</span>
                ${oppStrat ? `<span class="tag-chip red">${escHtml(oppStrat)}</span>` : ""}
              </div>
              <div class="turn-move-line">${escHtml(oppS0)}</div>
              ${oppS1 ? `<div class="turn-move-line">${escHtml(oppS1)}</div>` : ""}
              ${oppEvs.length ? `<ul class="turn-ev-list">${oppEvs.map((e) => `<li>${escHtml(e)}</li>`).join("")}</ul>` : ""}
            </div>
          </div>
          ${rngSummary ? `
            <div class="turn-rng-bar ${hasNotableRng ? "" : "calm"}">
              <div><b>🎲 ${L("本回合系统随机数 (RNG) 判定：", "Exact Turn RNG Resolution: ")}</b>${escHtml(rngSummary)}</div>
              ${rngDetailsHtml}
            </div>
          ` : ""}
          ${actionOrder.length ? `
            <details class="turn-timeline-box" open>
              <summary>⏱️ ${L(`真实行动顺序与双方出招结算明细（共 ${actionOrder.length} 条）`, `Chronological Action Order & Resolution (${actionOrder.length} events)`)}</summary>
              <ul class="turn-timeline-list">${actionOrder.map((ln) => `<li>${escHtml(ln)}</li>`).join("")}</ul>
            </details>
          ` : ""}
          ${fldEvs.length ? `<div class="turn-field-bar">🌍 ${L("全场环境变化:", "Field Changes:")} ${escHtml(fldEvs.join(" · "))}</div>` : ""}
        </div>
      </div>
    `;
  }).join("");
}

function refreshTurnFeedUi() {
  const feed = state.simData?.turn_feed || [];
  const container = document.getElementById("sim-turn-feed");
  if (container) {
    container.classList.toggle("unbounded", Boolean(state.feedUnbounded));
    container.innerHTML = renderSplitTurnFeed(feed);
  }
  const ordBtn = document.getElementById("btn-feed-order");
  if (ordBtn) ordBtn.textContent = state.feedOrder === "asc" ? T("btn_feed_order_asc") : T("btn_feed_order_desc");
  const unbBtn = document.getElementById("btn-feed-unbounded");
  if (unbBtn) {
    unbBtn.textContent = state.feedUnbounded ? T("btn_feed_unbounded_on") : T("btn_feed_unbounded_off");
    unbBtn.classList.toggle("primary", Boolean(state.feedUnbounded));
  }
  renderTurnFeedNav(feed);
  bindTurnFeedHandlers();
}

function bindTurnFeedHandlers() {
  const container = document.getElementById("sim-turn-feed");
  if (!container) return;
  container.querySelectorAll("[data-toggle-step]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.toggleStep;
      const card = container.querySelector(`.turn-card[data-turn-step="${k}"]`);
      const nextCollapsed = card ? !card.classList.contains("collapsed") : true;
      state.turnCollapsedMap[k] = nextCollapsed;
      if (state.simData) {
        refreshTurnFeedUi();
      }
    });
  });
  container.querySelectorAll("[data-rewind-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.rewindIdx);
      rewindSimToStep(idx);
    });
  });
}

async function rewindSimToStep(stepIndex) {
  if (!state.simSessionId) return;
  try {
    const nextState = await api(`/api/sim/${state.simSessionId}/rewind`, {
      method: "POST",
      body: JSON.stringify({ step_index: stepIndex, reseed_rng: true }),
    });
    // Prune collapsed flags for rewound future steps
    Object.keys(state.turnCollapsedMap).forEach((k) => {
      if (Number(k) > stepIndex) delete state.turnCollapsedMap[k];
    });
    state.selectedA0 = null;
    state.selectedA1 = null;
    renderSimState(nextState);
  } catch (err) {
    alert(L("回溯失败: ", "Rewind failed: ") + err.message);
  }
}

document.getElementById("btn-feed-expand-all")?.addEventListener("click", () => {
  if (!state.simData?.turn_feed?.length) return;
  state.simData.turn_feed.forEach((f) => { state.turnCollapsedMap[String(f.step)] = false; });
  refreshTurnFeedUi();
});

document.getElementById("btn-feed-collapse-all")?.addEventListener("click", () => {
  if (!state.simData?.turn_feed?.length) return;
  state.simData.turn_feed.forEach((f) => { state.turnCollapsedMap[String(f.step)] = true; });
  refreshTurnFeedUi();
});

document.getElementById("btn-feed-order")?.addEventListener("click", () => {
  state.feedOrder = state.feedOrder === "desc" ? "asc" : "desc";
  refreshTurnFeedUi();
});

document.getElementById("btn-feed-unbounded")?.addEventListener("click", () => {
  state.feedUnbounded = !state.feedUnbounded;
  refreshTurnFeedUi();
});

document.getElementById("sim-feed-filter")?.addEventListener("change", (e) => {
  state.feedFilter = e.target.value || "all";
  refreshTurnFeedUi();
});

document.getElementById("btn-sim-undo-last")?.addEventListener("click", () => {
  const feed = state.simData?.turn_feed || [];
  if (!feed.length) return;
  const last = feed[feed.length - 1];
  const idx = typeof last.step_index === "number" ? last.step_index : (Number(last.step) - 1);
  rewindSimToStep(idx);
});

// --- TAB 1 (LEVEL 2): Interactive Human-vs-AI Simulation ---
function renderSimControls(analysis) {
  const box = document.getElementById("sim-controls-container");
  if (analysis.finished) {
    const canUndo = Boolean(state.simData?.can_undo_last);
    box.innerHTML = `<div style="padding:12px;text-align:center;font-weight:700;font-size:15px;color:${analysis.won ? "#4ade80" : "#f87171"};">
      ${analysis.won ? L("🏆 胜利 (P1 WIN)!", "🏆 VICTORY (P1 WIN)!") : L("💥 战败 (P2 WIN)", "💥 DEFEAT (P2 WIN)")} — ${L("可点击上方「导出 PDF/PNG」保存复盘，或点击任意回合「⏪ 回溯重选」重演残局", "Export PDF/PNG above, or click 'Rewind Here' on any turn to replay a different line")}
      ${canUndo ? `<div style="margin-top:8px;"><button type="button" class="btn purple sm" id="btn-finished-undo">${T("btn_undo_last")}</button></div>` : ""}
    </div>`;
    box.querySelector("#btn-finished-undo")?.addEventListener("click", () => {
      const feed = state.simData?.turn_feed || [];
      if (feed.length) {
        const last = feed[feed.length - 1];
        rewindSimToStep(typeof last.step_index === "number" ? last.step_index : (Number(last.step) - 1));
      }
    });
    return;
  }

  const legal = analysis.legal_actions || { slot0: [], slot1_given_0: {} };
  const s0List = legal.slot0 || [];
  if (!s0List.some((x) => x.action === state.selectedA0)) state.selectedA0 = s0List.length ? s0List[0].action : 0;
  const s1List = legal.slot1_given_0[String(state.selectedA0)] || [];
  if (!s1List.some((x) => x.action === state.selectedA1)) state.selectedA1 = s1List.length ? s1List[0].action : 0;

  const slot0Title = analysis.phase === "teampreview_leads"
    ? L("选出首发 #1", "Pick Lead #1")
    : (analysis.phase === "teampreview_back" ? L("选出后排 #1", "Pick Back #1") : L("左位行动 (Slot 0)", "Left Slot Action (Slot 0)"));
  const slot1Title = analysis.phase === "teampreview_leads"
    ? L("选出首发 #2", "Pick Lead #2")
    : (analysis.phase === "teampreview_back" ? L("选出后排 #2", "Pick Back #2") : L("右位行动 (已自动排除冲突动作)", "Right Slot Action (Conflicts Filtered)"));

  const mkBtns = (list, sel, attr) => list.map((o) => {
    const lbl = state.lang === "en" ? o.label_en : o.label_zh;
    const cls = `act-btn ${o.action === sel ? "selected" : ""} ${o.is_tera ? "tera" : ""} ${o.is_mega ? "mega" : ""} ${o.is_switch ? "sw" : ""}`;
    return `<button class="${cls}" ${attr}="${o.action}">${escHtml(lbl)}</button>`;
  }).join("");

  box.innerHTML = `
    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
      <button class="btn purple sm" id="btn-adopt-nash">⚖️ ${L("采纳 Nash Max-Min", "Adopt Nash Max-Min")}</button>
      <button class="btn success sm" id="btn-adopt-ev">◆ ${L("采纳最优 EV", "Adopt Best EV")}</button>
      <button class="btn primary sm" id="btn-adopt-pol">🤖 ${L("采纳 RL 首选", "Adopt RL Top")}</button>
      <button class="btn sm" id="btn-adopt-heur">🧭 ${L("采纳启发式", "Adopt Heuristic")}</button>
    </div>
    <div class="slot-box">
      <div style="font-weight:700;color:var(--cyan);">${slot0Title}</div>
      <div class="action-list">${mkBtns(s0List, state.selectedA0, "data-a0")}</div>
    </div>
    <div class="slot-box">
      <div style="font-weight:700;color:var(--cyan);">${slot1Title}</div>
      <div class="action-list">${mkBtns(s1List, state.selectedA1, "data-a1")}</div>
    </div>
    <button id="btn-submit-turn" class="btn primary" style="width:100%;justify-content:center;padding:8px;font-size:13px;">⚡ ${L("执行已选组合动作", "Execute Selected Joint Action")}</button>
  `;

  box.querySelectorAll("[data-a0]").forEach((b) => b.addEventListener("click", () => { state.selectedA0 = Number(b.dataset.a0); renderSimControls(analysis); }));
  box.querySelectorAll("[data-a1]").forEach((b) => b.addEventListener("click", () => { state.selectedA1 = Number(b.dataset.a1); renderSimControls(analysis); }));
  box.querySelector("#btn-submit-turn").addEventListener("click", () => sendHumanAction({ a0: state.selectedA0, a1: state.selectedA1 }));
  box.querySelector("#btn-adopt-nash").addEventListener("click", () => sendHumanAction({ use_recommended: "nash_minimax" }));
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
  wpEl.textContent = `${L("胜率", "Win")} ${(an.win_prob * 100).toFixed(1)}%`;
  wpEl.className = `pill ${an.win_prob >= 0.5 ? "ok" : "warn"}`;
  const regEl = document.getElementById("sim-regime-badge");
  const regMap = { "Protect Lead": L("优势求稳", "Protect Lead"), Comeback: L("劣势搏杀", "Comeback"), Balanced: L("均势平衡", "Balanced") };
  regEl.textContent = `${regMap[an.risk_regime] || an.risk_regime || "Balanced"} · ${an.lookahead_depth || 2}${L("步前瞻", "-Ply")}`;
  regEl.className = "pill purple";
  if (data.settings && typeof data.settings.ots_mode === "boolean") {
    const otsSel = document.getElementById("sim-ots-mode");
    if (otsSel) otsSel.value = data.settings.ots_mode ? "true" : "false";
  }
  document.getElementById("btn-sim-export").style.display = "inline-flex";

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

  const branchEl = document.getElementById("sim-branch-badge");
  if (branchEl) {
    if (data.last_rewind && data.branch_count > 1) {
      branchEl.style.display = "inline-block";
      branchEl.textContent = L(
        `🔀 分支 #${data.branch_count} (回溯至 Step #${data.last_rewind.to_step} / Turn ${data.last_rewind.to_turn})`,
        `🔀 Branch #${data.branch_count} (Rewound to Step #${data.last_rewind.to_step} / Turn ${data.last_rewind.to_turn})`
      );
    } else {
      branchEl.style.display = "none";
    }
  }
  const undoBtn = document.getElementById("btn-sim-undo-last");
  if (undoBtn) {
    undoBtn.style.display = data.can_undo_last ? "inline-flex" : "none";
  }

  document.getElementById("sim-reasoning-box").innerHTML = renderReasoningHtml(an);
  renderGameTheorySummary(an.game_theory, "sim-gt-summary");
  document.getElementById("sim-heatmap-container").innerHTML = renderHeatmapHtml(an);
  document.getElementById("sim-pv-box").innerHTML = renderPvHtml(an);
  document.getElementById("sim-audit-box").innerHTML = renderAuditHtml(an);
  refreshTurnFeedUi();
}

async function sendHumanAction(payload) {
  if (!state.simSessionId) return;
  try {
    const nextState = await api(`/api/sim/${state.simSessionId}/act`, { method: "POST", body: JSON.stringify(payload) });
    state.selectedA0 = null; state.selectedA1 = null;
    renderSimState(nextState);
  } catch (err) {
    alert(L("执行失败: ", "Action failed: ") + err.message);
  }
}

document.getElementById("btn-sim-start").addEventListener("click", async () => {
  const btn = document.getElementById("btn-sim-start");
  btn.disabled = true; btn.textContent = T("btn_sim_starting");
  document.getElementById("sim-export-links").innerHTML = "";
  try {
    const res = await api("/api/sim/start", {
      method: "POST",
      body: JSON.stringify({
        p1_team_id: document.getElementById("sim-p1-team").value,
        p2_team_id: document.getElementById("sim-p2-team").value,
        battle_format: document.getElementById("sim-format").value,
        p2_agent_kind: document.getElementById("sim-p2-agent").value,
        ots_mode: document.getElementById("sim-ots-mode").value === "true",
        lookahead_depth: Number(document.getElementById("sim-depth").value),
        risk_mode: document.getElementById("sim-risk-mode").value,
      }),
    });
    state.simSessionId = res.session_id;
    state.turnCollapsedMap = {};
    state.selectedA0 = null; state.selectedA1 = null;
    renderSimState(res);
  } catch (err) {
    alert(L("无法开始模拟对战: ", "Failed to start simulation: ") + err.message);
  } finally {
    btn.disabled = false; btn.textContent = T("btn_sim_start");
  }
});

document.getElementById("btn-sim-export").addEventListener("click", async () => {
  if (!state.simSessionId) return;
  const btn = document.getElementById("btn-sim-export");
  btn.disabled = true; btn.textContent = T("btn_exporting");
  try {
    const res = await api(`/api/sim/${state.simSessionId}/export-report`, {
      method: "POST",
      body: JSON.stringify({ lang: state.lang }),
    });
    document.getElementById("sim-export-links").innerHTML = `
      <a href="${res.pdf_url}" target="_blank" style="color:#4ade80;font-weight:700;margin-right:8px;">📕 PDF (${res.num_pages}${L("页", "p")})</a>
      <a href="${res.overview_png_url}" target="_blank" style="color:var(--cyan);margin-right:8px;">🖼 ${L("总览 PNG", "Overview PNG")}</a>
      <a href="${res.json_url}" target="_blank" style="color:#cbd5e1;">JSON</a>
    `;
  } catch (err) {
    alert(L("导出报告失败: ", "Export failed: ") + err.message);
  } finally {
    btn.disabled = false; btn.textContent = T("btn_sim_export");
  }
});

document.getElementById("btn-sim-batch").addEventListener("click", async () => {
  const btn = document.getElementById("btn-sim-batch");
  const box = document.getElementById("batch-result-box");
  btn.disabled = true; btn.textContent = T("btn_sim_batching");
  box.style.display = "block";
  box.innerHTML = L("⏳ 正在本地 Showdown 引擎执行 3 局自动对战（RL+MaxMin 多步）并生成复盘报告...", "⏳ Running 3 automated Showdown games (RL+MaxMin) and generating report...");
  try {
    const res = await api("/api/sim/batch", {
      method: "POST",
      body: JSON.stringify({
        p1_team_id: document.getElementById("sim-p1-team").value,
        p2_team_id: document.getElementById("sim-p2-team").value,
        battle_format: document.getElementById("sim-format").value,
        p1_agent: "rl_minimax",
        p2_agent: document.getElementById("sim-p2-agent").value,
        ots_mode: document.getElementById("sim-ots-mode").value === "true",
        lookahead_depth: Number(document.getElementById("sim-depth").value),
        n_games: 3,
        export_sample_report: true,
        lang: state.lang,
      }),
    });
    const rep = res.sample_report;
    box.innerHTML = `
      <div class="card-title">📊 ${L("批量模拟结果:", "Batch Result:")} ${escHtml(res.p1_team)} vs ${escHtml(res.p2_team)}</div>
      <div><b>P1 ${L("胜率", "Winrate")}: ${(res.p1_winrate * 100).toFixed(1)}%</b> (${res.p1_wins}W / ${res.p2_wins}L) · ${L("平均回合", "Avg Turns")}: ${res.avg_turns}
      ${rep ? ` · ${L("合理性", "Rationality")}: <b>${rep.rationality_score}/100</b> · <a href="${rep.pdf_url}" target="_blank" style="color:#4ade80;font-weight:700;">📕 PDF</a> · <a href="${rep.overview_png_url}" target="_blank" style="color:var(--cyan);">🖼 PNG</a>` : ""}</div>
    `;
  } catch (err) {
    box.innerHTML = `<span class="val-neg">${L("批量模拟失败: ", "Batch failed: ")}${escHtml(err.message)}</span>`;
  } finally {
    btn.disabled = false; btn.textContent = T("btn_sim_batch");
  }
});

// --- TAB 2 (LEVEL 1): Deep Active + Bench Scenario Sandbox ---
function getEvPresetOptions() {
  return [
    ["fast_spa", L("极速特攻 (252特攻/252速度 胆小)", "Fast SpA (252 SpA / 252 Spe Timid)")],
    ["modest_spa", L("耐久特攻 (252HP/252特攻 内敛)", "Bulky SpA (252 HP / 252 SpA Modest)")],
    ["fast_atk", L("极速物攻 (252攻击/252速度 爽朗)", "Fast Atk (252 Atk / 252 Spe Jolly)")],
    ["adamant_atk", L("耐久物攻 (252HP/252攻击 固执)", "Bulky Atk (252 HP / 252 Atk Adamant)")],
    ["bulky_support", L("耐久辅助 (252HP/124物防/132特防)", "Bulky Support (252 HP / 124 Def / 132 SpD)")],
    ["trick_room_0spe", L("空间0速物攻 (勇敢 0速)", "Trick Room Atk (Brave 0 Spe IV)")],
    ["tr_spa_0spe", L("空间0速特攻 (冷静 0速)", "Trick Room SpA (Quiet 0 Spe IV)")],
  ];
}

function getStatusOptions() {
  return [
    ["", L("正常", "Healthy")],
    ["brn", L("灼伤", "Burn")],
    ["par", L("麻痹", "Paralyze")],
    ["slp", L("睡眠", "Sleep")],
    ["psn", L("中毒", "Poison")],
    ["tox", L("剧毒", "Toxic")],
    ["frz", L("冰冻", "Freeze")],
  ];
}

function populateScenarioPresetSelect() {
  const sel = document.getElementById("sc-preset-select");
  if (!sel || !state.scenarioPresets.length) return;
  const prev = sel.value;
  sel.innerHTML = state.scenarioPresets
    .map((p) => `<option value="${escHtml(p.preset_id)}">${escHtml(fmtPair(p.name_zh, p.name_en))}</option>`)
    .join("");
  if (prev && state.scenarioPresets.some((p) => p.preset_id === prev)) sel.value = prev;
  const curP = state.scenarioPresets.find((p) => p.preset_id === sel.value);
  if (curP) document.getElementById("sc-preset-desc").textContent = fmtPair(curP.description_zh, curP.description_en);
}

async function loadScenarioPresets() {
  try {
    const res = await api("/api/scenario/presets");
    state.scenarioPresets = res.presets || [];
    populateScenarioPresetSelect();
    if (state.scenarioPresets.length) applyScenarioPreset(state.scenarioPresets[0].preset_id);
  } catch (_e) {}
}

function applyScenarioPreset(presetId) {
  const p = state.scenarioPresets.find((x) => x.preset_id === presetId);
  if (!p) return;
  state.scenarioSpec = JSON.parse(JSON.stringify(p));
  document.getElementById("sc-preset-desc").textContent = fmtPair(p.description_zh, p.description_en);
  document.getElementById("sc-format").value = p.battle_format || "gen9vgc2025regi";
  document.getElementById("sc-ots").value = String(Boolean(p.ots_mode));
  document.getElementById("sc-turn").value = p.turn || 2;
  document.getElementById("sc-weather").value = p.weather || "none";
  document.getElementById("sc-weather-turns").value = p.weather_turns || 4;
  document.getElementById("sc-terrain").value = p.terrain || "none";
  document.getElementById("sc-terrain-turns").value = p.terrain_turns || 4;
  document.getElementById("sc-tr").checked = Boolean(p.trick_room);
  document.getElementById("sc-tr-turns").value = p.trick_room_turns || 4;
  document.getElementById("sc-my-tw").checked = Boolean(p.my_tailwind);
  document.getElementById("sc-my-tw-turns").value = p.my_tailwind_turns || 3;
  document.getElementById("sc-opp-tw").checked = Boolean(p.opp_tailwind);
  document.getElementById("sc-opp-tw-turns").value = p.opp_tailwind_turns || 3;
  document.getElementById("sc-my-ref").checked = Boolean(p.my_reflect);
  document.getElementById("sc-my-ls").checked = Boolean(p.my_lightscreen);
  document.getElementById("sc-opp-ref").checked = Boolean(p.opp_reflect);
  document.getElementById("sc-opp-ls").checked = Boolean(p.opp_lightscreen);
  document.getElementById("sc-my-tera-used").checked = Boolean(p.my_used_tera);
  document.getElementById("sc-opp-tera-used").checked = Boolean(p.opp_used_tera);
  const myMegaEl = document.getElementById("sc-my-mega-used");
  const oppMegaEl = document.getElementById("sc-opp-mega-used");
  if (myMegaEl) myMegaEl.checked = Boolean(p.my_used_mega);
  if (oppMegaEl) oppMegaEl.checked = Boolean(p.opp_used_mega);
  document.getElementById("sc-export-links").innerHTML = "";
  renderScenarioMonsEditor();
}

function importTeamIntoScenario(side, teamId) {
  const t = state.teams.find((x) => x.team_id === teamId);
  if (!t || !state.scenarioSpec) return;
  const arr = (t.slots || []).slice(0, 4).map((s, idx) => ({
    species: s.species_en, hp_pct: 100, fainted: false, status: "",
    item: s.item_en || "", ability: s.ability_en || "", tera_type: s.tera_type_en || "Stellar",
    is_tera: false, first_turn: false, protect_counter: 0,
    nature: s.nature_en || "Timid", evs: s.evs || {}, ivs: s.ivs || {}, ev_preset: "",
    boosts: { atk: 0, def: 0, spa: 0, spd: 0, spe: 0 },
    moves: (s.moves || []).map((m) => m.en || "").filter(Boolean),
    revealed: side === "my" || idx < 2,
  }));
  if (side === "my") state.scenarioSpec.my_team = arr;
  else state.scenarioSpec.opp_team = arr;
  renderScenarioMonsEditor();
}

async function replaceScenarioMonSpecies(side, idx, rawSpecies) {
  const list = side === "my" ? state.scenarioSpec.my_team : state.scenarioSpec.opp_team;
  const mon = list[idx];
  if (!mon || !rawSpecies) return;
  const isMegaCandidate = /-mega|mega[xyz]?$/i.test(String(rawSpecies).replace(/\s+/g, ""));
  if (isMegaCandidate) {
    const otherMega = list.find((m, i) => i !== idx && /-mega|mega[xyz]?$/i.test(String(m.species || "").replace(/\s+/g, "")));
    if (otherMega) {
      alert(L(
        `规则限制：单场对战每方最多只能有 1 只宝可梦触发超级进化！当前同侧已存在 ${trEntity("species", otherMega.species)}，请先将其改回普通形态后再切换。`,
        `Rule limit: At most 1 Mega-Evolved Pokémon per side! ${otherMega.species} is already Mega-Evolved on this side.`
      ));
      return;
    }
    const megaChk = document.getElementById(side === "my" ? "sc-my-mega-used" : "sc-opp-mega-used");
    if (megaChk) megaChk.checked = true;
  }
  try {
    const det = await api(`/api/species/${encodeURIComponent(rawSpecies)}`);
    if (det.found) {
      mon.species = det.en;
      if (det.abilities?.length) mon.ability = det.abilities[0].en;
      if (det.default_tera_en) mon.tera_type = det.default_tera_en;
      if (det.recommended_moves?.length) mon.moves = det.recommended_moves.map((m) => m.en).filter(Boolean);
    } else {
      mon.species = rawSpecies;
    }
  } catch (_e) {
    mon.species = rawSpecies;
  }
  renderScenarioMonsEditor();
}

function renderScenarioMonsEditor() {
  if (!state.scenarioSpec) return;
  const box = document.getElementById("sc-mons-editor");
  const evOpts = getEvPresetOptions();
  const stOpts = getStatusOptions();

  const mkEditor = (mon, side, idx) => {
    const isOpp = side === "opp";
    const isActive = idx < 2;
    const roleLbl = isActive
      ? (isOpp ? L(`🔴 敌方场上 #${idx + 1}`, `🔴 P2 Active #${idx + 1}`) : L(`🔵 己方场上 #${idx + 1}`, `🔵 P1 Active #${idx + 1}`))
      : (isOpp ? L(`🔴 敌方后备 #${idx - 1}`, `🔴 P2 Bench #${idx - 1}`) : L(`🔵 己方后备 #${idx - 1}`, `🔵 P1 Bench #${idx - 1}`));
    const mvs = mon.moves || [];
    const boosts = mon.boosts || { atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };
    const hpVal = mon.fainted ? 0 : (mon.hp_pct ?? 100);
    const swapPartnerIdx = isActive ? idx + 2 : idx - 2;
    const swapLbl = isActive ? T("btn_to_bench") : T("btn_to_active");
    const spDisplay = trEntity("species", mon.species);
    const itemDisplay = trEntity("items", mon.item);
    const abDisplay = trEntity("abilities", mon.ability);

    return `
      <div class="sc-mon-editor ${isOpp ? "opp" : ""}" data-sc-side="${side}" data-sc-idx="${idx}" style="${mon.fainted ? "opacity:0.65;" : ""}">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:4px;margin-bottom:5px;flex-wrap:wrap;">
          <div style="display:flex;align-items:center;gap:6px;">
            ${renderSprite(mon.species, { size: 34, flip: !isOpp, fainted: mon.fainted, isTera: mon.is_tera, teraType: mon.tera_type })}
            <b>${roleLbl}</b>
          </div>
          <div style="display:flex;gap:4px;align-items:center;">
            <button type="button" class="btn sm primary" data-sc-pick-kind="species" data-sc-pick-pos="${side}:${idx}">${T("btn_swap_mon")}</button>
            <button type="button" class="btn sm" data-sc-swap="${side}:${idx}:${swapPartnerIdx}">${swapLbl}</button>
          </div>
        </div>

        <div class="form-row">
          ${renderPickButtonHtml(spDisplay, T("lbl_species"), `data-sc-pick-kind="species" data-sc-pick-pos="${side}:${idx}"`)}
          <select data-scf="ev_preset">
            <option value="">${L("自定义 / 导入努力值", "Custom / Imported EVs")}</option>
            ${evOpts.map(([k, l]) => `<option value="${k}" ${mon.ev_preset === k ? "selected" : ""}>${escHtml(l)}</option>`).join("")}
          </select>
        </div>

        <div class="sc-hp-bar-row">
          <span class="mon-meta" style="min-width:34px;">HP%</span>
          <input type="range" min="0" max="100" data-scf="hp_range" value="${hpVal}" />
          <input type="number" min="0" max="100" data-scf="hp_pct" value="${hpVal}" style="width:52px;" />
          <select data-scf="status" style="width:94px;">
            ${stOpts.map(([k, l]) => `<option value="${k}" ${(mon.status || "") === k ? "selected" : ""}>${escHtml(l)}</option>`).join("")}
          </select>
          <label style="font-size:11px;white-space:nowrap;"><input type="checkbox" data-scf="fainted" ${mon.fainted || hpVal <= 0 ? "checked" : ""} /> ${T("lbl_fainted")}</label>
        </div>

        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:5px;font-size:11px;">
          <label><input type="checkbox" data-scf="is_tera" ${mon.is_tera ? "checked" : ""} /> ${T("lbl_is_tera")}</label>
          ${isActive ? `
            <label><input type="checkbox" data-scf="first_turn" ${mon.first_turn ? "checked" : ""} /> ${T("lbl_first_turn")}</label>
            <label>${T("lbl_protect_cnt")}
              <select data-scf="protect_counter" style="padding:1px 4px;font-size:11px;">
                <option value="0" ${Number(mon.protect_counter || 0) === 0 ? "selected" : ""}>0 (100%)</option>
                <option value="1" ${Number(mon.protect_counter || 0) === 1 ? "selected" : ""}>1 (33%)</option>
                <option value="2" ${Number(mon.protect_counter || 0) === 2 ? "selected" : ""}>2 (11%)</option>
              </select>
            </label>
          ` : (isOpp ? `
            <label style="color:#fde68a;"><input type="checkbox" data-scf="revealed" ${mon.revealed ? "checked" : ""} /> ${T("lbl_revealed")}</label>
          ` : `<span class="mon-meta">${T("lbl_bench_hint")}</span>`)}
        </div>

        ${isActive ? `
          <div class="sc-boost-grid">
            ${["atk", "def", "spa", "spd", "spe"].map((bk) => `
              <div class="sc-boost-cell">
                <div class="mon-meta" style="font-size:10px;">${STAT_LABELS[bk][state.lang]}</div>
                <input type="number" min="-6" max="6" data-sc-boost="${bk}" value="${Number(boosts[bk] || 0)}" />
              </div>
            `).join("")}
          </div>
        ` : ""}

        <div class="form-row">
          ${renderPickButtonHtml(itemDisplay, T("ph_pick_item"), `data-sc-pick-kind="item" data-sc-pick-pos="${side}:${idx}"`)}
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;">
            ${renderPickButtonHtml(abDisplay, T("ph_pick_ability"), `data-sc-pick-kind="ability" data-sc-pick-pos="${side}:${idx}"`)}
            ${renderTeraSelectHtml(mon.tera_type, `data-scf="tera_type" style="width:100%;"`, isOpp)}
          </div>
        </div>
        <div class="form-row" style="margin-bottom:0;">
          ${[0, 1, 2, 3].map((mi) =>
            renderPickButtonHtml(trEntity("moves", mvs[mi]), `${T("ph_pick_move")} #${mi + 1}`, `data-sc-pick-kind="move" data-sc-pick-pos="${side}:${idx}:${mi}"`)
          ).join("")}
        </div>
      </div>
    `;
  };

  const myTeam = state.scenarioSpec.my_team || [];
  const oppTeam = state.scenarioSpec.opp_team || [];
  box.innerHTML = `
    <div class="sc-section-hdr"><span>${T("sc_active_hdr")}</span><span class="mon-meta">${L("视角统一：上方对手(远侧) / 下方己方(近侧)", "Unified View: Opponent Top (Far) / Own Bottom (Near)")}</span></div>
    <div class="sc-mons-grid">
      ${oppTeam.slice(0, 2).map((m, i) => mkEditor(m, "opp", i)).join("")}
    </div>
    <div class="stage-divider" style="margin:8px 0;">
      <span>⚔️ ${L("对战中线 · 上方对手 P2 (远侧) vs 下方己方 P1 (近侧)", "BATTLE LINE · P2 OPPONENT (TOP) vs P1 OWN (BOTTOM)")}</span>
    </div>
    <div class="sc-mons-grid">
      ${myTeam.slice(0, 2).map((m, i) => mkEditor(m, "my", i)).join("")}
    </div>
    <div class="sc-section-hdr" style="margin-top:12px;"><span>${T("sc_bench_hdr")}</span></div>
    <div class="sc-mons-grid">
      ${oppTeam.slice(2, 4).map((m, i) => mkEditor(m, "opp", i + 2)).join("")}
    </div>
    <div class="sc-mons-grid" style="margin-top:8px;">
      ${myTeam.slice(2, 4).map((m, i) => mkEditor(m, "my", i + 2)).join("")}
    </div>
  `;

  // Bind universal picker triggers for Species / Item / Ability / Move (1-click instant switching!)
  box.querySelectorAll("[data-sc-pick-kind]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const kind = btn.dataset.scPickKind;
      const parts = btn.dataset.scPickPos.split(":");
      const side = parts[0], idx = Number(parts[1]), mi = parts[2] !== undefined ? Number(parts[2]) : -1;
      const list = side === "my" ? state.scenarioSpec.my_team : state.scenarioSpec.opp_team;
      const mon = list[idx];
      if (!mon) return;
      const spLbl = trEntity("species", mon.species);
      const scFmt = document.getElementById("sc-format")?.value || "";
      if (kind === "species") {
        openCatalogPicker("species", { title: L(`🔄 更换宝可梦 (${spLbl})`, `🔄 Swap Pokémon (${spLbl})`), battleFormat: scFmt, allowClear: false }, (val) => replaceScenarioMonSpecies(side, idx, val));
      } else if (kind === "item") {
        openCatalogPicker("item", { title: L(`🎒 选择道具 — ${spLbl}`, `🎒 Select Item — ${spLbl}`), battleFormat: scFmt, allowClear: true }, (val) => { mon.item = val; renderScenarioMonsEditor(); });
      } else if (kind === "ability") {
        openCatalogPicker("ability", { title: L(`✨ 选择特性 — ${spLbl}`, `✨ Select Ability — ${spLbl}`), species: mon.species, battleFormat: scFmt, allowClear: true }, (val) => { mon.ability = val; renderScenarioMonsEditor(); });
      } else if (kind === "move") {
        openCatalogPicker("move", { title: L(`⚔️ 选择招式 #${mi + 1} — ${spLbl}`, `⚔️ Select Move #${mi + 1} — ${spLbl}`), species: mon.species, battleFormat: scFmt, allowClear: true }, (val) => {
          if (!mon.moves) mon.moves = ["", "", "", ""];
          mon.moves[mi] = val;
          renderScenarioMonsEditor();
        });
      }
    });
  });

  box.querySelectorAll("[data-sc-swap]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [side, aStr, bStr] = btn.dataset.scSwap.split(":");
      const list = side === "my" ? state.scenarioSpec.my_team : state.scenarioSpec.opp_team;
      const a = Number(aStr), b = Number(bStr);
      if (list[a] && list[b]) { const tmp = list[a]; list[a] = list[b]; list[b] = tmp; renderScenarioMonsEditor(); }
    });
  });

  box.querySelectorAll(".sc-mon-editor").forEach((card) => {
    const side = card.dataset.scSide;
    const idx = Number(card.dataset.scIdx);
    const mon = (side === "my" ? state.scenarioSpec.my_team : state.scenarioSpec.opp_team)[idx];
    if (!mon) return;
    card.querySelectorAll("[data-scf]").forEach((inp) => {
      const evType = inp.type === "range" ? "input" : "change";
      inp.addEventListener(evType, () => {
        const f = inp.dataset.scf;
        if (f === "hp_range" || f === "hp_pct") {
          const v = Math.max(0, Math.min(100, Number(inp.value) || 0));
          mon.hp_pct = v; mon.fainted = v <= 0;
          const other = card.querySelector(f === "hp_range" ? '[data-scf="hp_pct"]' : '[data-scf="hp_range"]');
          if (other) other.value = v;
          const fcb = card.querySelector('[data-scf="fainted"]');
          if (fcb) fcb.checked = mon.fainted;
          if (f === "hp_pct") renderScenarioMonsEditor();
          return;
        }
        if (f === "fainted") { mon.fainted = inp.checked; mon.hp_pct = inp.checked ? 0 : Math.max(10, mon.hp_pct || 100); renderScenarioMonsEditor(); return; }
        if (inp.type === "checkbox") mon[f] = inp.checked;
        else if (f === "protect_counter") mon[f] = Number(inp.value) || 0;
        else mon[f] = inp.value.trim();
        if (f === "is_tera" || f === "tera_type" || f === "status") renderScenarioMonsEditor();
      });
    });
    card.querySelectorAll("[data-sc-boost]").forEach((inp) => {
      inp.addEventListener("change", () => {
        if (!mon.boosts) mon.boosts = { atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };
        mon.boosts[inp.dataset.scBoost] = Math.max(-6, Math.min(6, Number(inp.value) || 0));
      });
    });
  });
}

function collectScenarioPayload() {
  return {
    battle_format: document.getElementById("sc-format").value,
    ots_mode: document.getElementById("sc-ots").value === "true",
    turn: Number(document.getElementById("sc-turn").value) || 2,
    weather: document.getElementById("sc-weather").value,
    weather_turns: Number(document.getElementById("sc-weather-turns").value) || 4,
    terrain: document.getElementById("sc-terrain").value,
    terrain_turns: Number(document.getElementById("sc-terrain-turns").value) || 4,
    trick_room: document.getElementById("sc-tr").checked,
    trick_room_turns: Number(document.getElementById("sc-tr-turns").value) || 4,
    my_tailwind: document.getElementById("sc-my-tw").checked,
    my_tailwind_turns: Number(document.getElementById("sc-my-tw-turns").value) || 3,
    opp_tailwind: document.getElementById("sc-opp-tw").checked,
    opp_tailwind_turns: Number(document.getElementById("sc-opp-tw-turns").value) || 3,
    my_reflect: document.getElementById("sc-my-ref").checked,
    my_lightscreen: document.getElementById("sc-my-ls").checked,
    opp_reflect: document.getElementById("sc-opp-ref").checked,
    opp_lightscreen: document.getElementById("sc-opp-ls").checked,
    my_used_tera: document.getElementById("sc-my-tera-used").checked,
    opp_used_tera: document.getElementById("sc-opp-tera-used").checked,
    my_used_mega: Boolean(document.getElementById("sc-my-mega-used")?.checked),
    opp_used_mega: Boolean(document.getElementById("sc-opp-mega-used")?.checked),
    lookahead_depth: Number(document.getElementById("sc-depth").value),
    risk_mode: document.getElementById("sc-risk").value,
    lang: state.lang,
    my_team: state.scenarioSpec.my_team,
    opp_team: state.scenarioSpec.opp_team,
  };
}

function renderScenarioResult(an) {
  state.scenarioAnalysis = an;
  const wpEl = document.getElementById("sc-winprob-badge");
  wpEl.textContent = `${L("胜率", "Win")} ${(an.win_prob * 100).toFixed(1)}% · ${an.risk_regime || "Balanced"}`;
  wpEl.className = `pill ${an.win_prob >= 0.5 ? "ok" : "warn"}`;
  document.getElementById("sc-board-container").innerHTML = renderBoardHtml(an);
  document.getElementById("sc-recs-container").innerHTML = renderRecsHtml(an, false);
  document.getElementById("sc-reasoning-box").innerHTML = renderReasoningHtml(an);
  renderGameTheorySummary(an.game_theory, "sc-gt-summary");
  document.getElementById("sc-heatmap-container").innerHTML = renderHeatmapHtml(an);
  document.getElementById("sc-pv-box").innerHTML = renderPvHtml(an);
  document.getElementById("sc-audit-box").innerHTML = renderAuditHtml(an);
}

document.getElementById("sc-preset-select").addEventListener("change", (e) => applyScenarioPreset(e.target.value));
document.getElementById("btn-sc-load-my").addEventListener("click", () => importTeamIntoScenario("my", document.getElementById("sc-import-my-team").value));
document.getElementById("btn-sc-load-opp").addEventListener("click", () => importTeamIntoScenario("opp", document.getElementById("sc-import-opp-team").value));

document.getElementById("btn-sc-run").addEventListener("click", async () => {
  if (!state.scenarioSpec) return;
  const btn = document.getElementById("btn-sc-run");
  btn.disabled = true; btn.textContent = T("btn_sc_running");
  try {
    const res = await api("/api/scenario/analyze", { method: "POST", body: JSON.stringify(collectScenarioPayload()) });
    renderScenarioResult(res.analysis);
  } catch (err) {
    alert(L("场景推理失败: ", "Scenario inference failed: ") + err.message);
  } finally {
    btn.disabled = false; btn.textContent = T("btn_sc_run");
  }
});

document.getElementById("btn-sc-export").addEventListener("click", async () => {
  if (!state.scenarioSpec) return;
  const btn = document.getElementById("btn-sc-export");
  btn.disabled = true; btn.textContent = T("btn_exporting");
  try {
    const res = await api("/api/scenario/export-report", { method: "POST", body: JSON.stringify(collectScenarioPayload()) });
    document.getElementById("sc-export-links").innerHTML = `
      <a href="${res.pdf_url}" target="_blank" style="color:#4ade80;font-weight:700;margin-right:6px;">📕 PDF (${res.num_pages}${L("页", "p")})</a>
      <a href="${res.overview_png_url}" target="_blank" style="color:var(--cyan);">🖼 PNG</a>
    `;
  } catch (err) {
    alert(L("场景报告导出失败: ", "Scenario export failed: ") + err.message);
  } finally {
    btn.disabled = false; btn.textContent = T("btn_sc_export");
  }
});

// --- TAB 3 (LEVEL 3): Format / Rule Environment Meta Explorer ---
function renderMetaTeamPool() {
  const box = document.getElementById("meta-team-checkboxes");
  if (!box) return;
  box.innerHTML = state.teams.map((t) => {
    const checked = state.metaSelectedIds.has(t.team_id);
    return `
      <label class="meta-check-item">
        <input type="checkbox" data-meta-tid="${escHtml(t.team_id)}" ${checked ? "checked" : ""} />
        <div style="flex:1;">
          <div><b>${t.is_custom ? L("[自定义] ", "[Custom] ") : ""}${escHtml(fmtPair(t.name_zh, t.name_en))}</b> ${t.regulation ? `<span class="tag-chip purple">${escHtml(t.regulation === "自定义" ? L("自定义", "Custom") : t.regulation)}</span>` : ""}</div>
          ${renderMiniSpriteStrip(t.slots, 28)}
          <div class="mon-meta">${(t.slots || []).map((s) => fmtPair(s.species_zh, s.species_en)).join(" / ")}</div>
        </div>
      </label>
    `;
  }).join("");
  box.querySelectorAll("[data-meta-tid]").forEach((cb) => {
    cb.addEventListener("change", () => {
      if (cb.checked) state.metaSelectedIds.add(cb.dataset.metaTid);
      else state.metaSelectedIds.delete(cb.dataset.metaTid);
    });
  });
}

document.getElementById("btn-meta-run").addEventListener("click", async () => {
  const tids = Array.from(state.metaSelectedIds);
  if (tids.length < 2) { alert(L("请至少勾选 2 支队伍参与规则环境仿真！", "Please select at least 2 teams!")); return; }
  const btn = document.getElementById("btn-meta-run");
  const sumBox = document.getElementById("meta-summary-container");
  btn.disabled = true; btn.textContent = T("btn_meta_running");
  sumBox.innerHTML = L(`⏳ 正在规则 ${document.getElementById("meta-format").value} 下对 ${tids.length} 支队伍进行两两对抗并求解纳什均衡...`, `⏳ Running round-robin for ${tids.length} teams under ${document.getElementById("meta-format").value}...`);
  try {
    const res = await api("/api/meta/explore", {
      method: "POST",
      body: JSON.stringify({
        battle_format: document.getElementById("meta-format").value,
        team_ids: tids,
        games_per_pair: Number(document.getElementById("meta-games").value),
        agent_kind: document.getElementById("meta-agent").value,
        ots_mode: document.getElementById("meta-ots").value === "true",
        candidate_team_id: document.getElementById("meta-candidate").value || null,
      }),
    });
    state.metaResult = res;
    const rows = res.team_ids.map((id, i) => ({
      name: fmtPair(res.team_names_zh[i], res.team_names_en[i]),
      nash: res.nash_weights[i] * 100,
      elo: res.elo[i],
      evNash: res.expected_vs_nash[i] * 100,
    })).sort((a, b) => b.nash - a.nash || b.elo - a.elo);

    const candBanner = res.candidate_eval
      ? `<div style="margin-bottom:10px;padding:8px 10px;border-radius:7px;background:${res.candidate_eval.is_meta_breaker ? "rgba(22,163,74,0.18)" : "rgba(245,158,11,0.16)"};border:1px solid ${res.candidate_eval.is_meta_breaker ? "#22c55e" : "#f59e0b"};">
          <b>🎯 ${L("破阵测试", "Meta-Breaker Eval")} (${escHtml(res.candidate_eval.team_name)}):</b>
          ${L("对均衡胜率", "vs Nash")} <b>${(res.candidate_eval.expected_winrate_vs_nash * 100).toFixed(1)}%</b> ·
          ${L("最劣对局", "Worst")} <b>${(res.candidate_eval.worst_matchup_winrate * 100).toFixed(1)}%</b> ·
          ${res.candidate_eval.is_meta_breaker ? `<span class="val-pos">✅ ${L("认证破阵优势阵容", "Certified Meta-Breaker")}</span>` : `<span class="mon-meta">⚖️ ${L("均衡阵容", "Balanced")}</span>`}
        </div>` : "";

    sumBox.innerHTML = `
      ${candBanner}
      <div class="mon-meta" style="margin-bottom:8px;">${L("赛制", "Format")}: <b>${escHtml(res.battle_format)}</b> · ${res.ots_mode ? "OTS" : "CTS"} · ${L("引擎", "Engine")}: ${res.agent_kind} · Exploitability: <b>${res.exploitability.toFixed(4)}</b></div>
      ${rows.map((r, rank) => `
        <div style="margin-bottom:8px;">
          <div style="display:flex;justify-content:space-between;">
            <b>#${rank + 1} ${escHtml(r.name)}</b>
            <span>Nash <b style="color:#c4b5fd;">${r.nash.toFixed(1)}%</b> · Elo <b>${r.elo.toFixed(0)}</b> · ${L("对均衡", "vs Nash")} ${r.evNash.toFixed(1)}%</span>
          </div>
          <div class="meta-bar-track"><div class="meta-bar-fill" style="width:${Math.max(2, r.nash)}%;"></div></div>
        </div>
      `).join("")}
    `;

    const matCard = document.getElementById("meta-matrix-card");
    matCard.style.display = "block";
    let mHtml = `<div class="heatmap-scroll"><table class="heatmap"><thead><tr><th>${L("行队伍 \\ 列对手", "Row \\ Col")}</th>`;
    res.team_names_zh.forEach((z, j) => { mHtml += `<th>${escHtml(fmtPair(z, res.team_names_en[j]))}</th>`; });
    mHtml += `</tr></thead><tbody>`;
    res.winrate_matrix.forEach((row, i) => {
      mHtml += `<tr><td style="text-align:left;font-weight:700;">${escHtml(fmtPair(res.team_names_zh[i], res.team_names_en[i]))}</td>`;
      row.forEach((wr, j) => {
        const bg = i === j ? "rgba(51,65,85,0.4)" : heatBg((wr - 0.5) * 2.0);
        mHtml += `<td style="background:${bg};"><b>${(wr * 100).toFixed(0)}%</b></td>`;
      });
      mHtml += `</tr>`;
    });
    mHtml += `</tbody></table></div>`;
    document.getElementById("meta-matrix-container").innerHTML = mHtml;
  } catch (err) {
    sumBox.innerHTML = `<span class="val-neg">${L("环境探索失败: ", "Meta exploration failed: ")}${escHtml(err.message)}</span>`;
  } finally {
    btn.disabled = false; btn.textContent = T("btn_meta_run");
  }
});

// --- TAB 5: Visual Team Builder (Click-to-Switch Species / Item / Ability / Moves / Tera / Nature) ---
function renderTeamList() {
  const box = document.getElementById("tb-team-list");
  box.innerHTML = state.teams.map((t) => `
    <div class="team-list-item ${t.team_id === state.activeTeamId ? "active" : ""}" data-tid="${escHtml(t.team_id)}">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;">
        <b>${escHtml(fmtPair(t.name_zh, t.name_en))}</b>
        ${t.is_custom ? `<button class="btn danger sm" data-del-tid="${escHtml(t.team_id)}">${L("删", "Del")}</button>` : `<span class="tag-chip purple">${escHtml(t.regulation || t.archetype)}</span>`}
      </div>
      ${renderMiniSpriteStrip(t.slots, 28)}
      <div class="mon-meta" style="margin-top:3px;">${(t.slots || []).map((s) => fmtPair(s.species_zh, s.species_en)).join(" / ")}</div>
    </div>
  `).join("");

  box.querySelectorAll("[data-tid]").forEach((el) => {
    el.addEventListener("click", (e) => { if (e.target.dataset.delTid) return; loadTeamIntoEditor(el.dataset.tid); });
  });
  box.querySelectorAll("[data-del-tid]").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      if (!confirm(L("确认删除此自定义阵容？", "Delete this custom team?"))) return;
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
      species_en: "", species_zh: "", sprite_id: "", item_en: "", item_zh: "",
      ability_en: "", ability_zh: "", ability_options: [],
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
  // Auto-align Team Builder validation format to the team's primary regulation (e.g. Champions Reg M-D/M-B)
  const tbFmtSel = document.getElementById("tb-format");
  if (tbFmtSel && t.formats?.length && [...tbFmtSel.options].some((o) => o.value === t.formats[0])) {
    tbFmtSel.value = t.formats[0];
  }
  renderTeamList();
  renderEditorSlots();
}

function clearEditorSlot(idx) {
  state.editorSlots[idx] = {
    species_en: "", species_zh: "", sprite_id: "", item_en: "", item_zh: "",
    ability_en: "", ability_zh: "", ability_options: [],
    tera_type_en: "Stellar", tera_type_zh: "星晶", nature_en: "Serious", nature_zh: "认真",
    level: 50,
    evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 },
    ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
    moves: [{ en: "", zh: "" }, { en: "", zh: "" }, { en: "", zh: "" }, { en: "", zh: "" }],
    stats_lv50: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 },
  };
  renderEditorSlots();
}

async function replaceEditorSlotSpecies(idx, rawSpecies) {
  const slot = state.editorSlots[idx];
  if (!slot) return;
  const val = String(rawSpecies || "").trim();
  if (!val) { clearEditorSlot(idx); return; }
  const tbFmt = document.getElementById("tb-format")?.value || "";
  try {
    const det = await api(`/api/species/${encodeURIComponent(val)}?battle_format=${encodeURIComponent(tbFmt)}`);
    if (det.found) {
      slot.species_en = det.en;
      slot.species_zh = det.zh;
      slot.sprite_id = det.sprite_id || "";
      slot.ability_options = det.abilities || [];
      if (det.abilities?.length) { slot.ability_en = det.abilities[0].en; slot.ability_zh = det.abilities[0].zh; }
      if (det.suggested_item && isChampionsFmt(tbFmt)) {
        slot.item_en = det.suggested_item.en;
        slot.item_zh = det.suggested_item.zh;
      }
      if (det.default_evs && isChampionsFmt(tbFmt)) {
        slot.evs = { ...det.default_evs };
      }
      if (det.default_tera_en !== undefined) { slot.tera_type_en = det.default_tera_en; slot.tera_type_zh = det.default_tera_zh || det.default_tera_en; }
      const legalSet = new Set((det.learnset || []).map((m) => (m.en || "").toLowerCase()));
      const recMoves = det.recommended_moves || [];
      const curMoves = slot.moves || [{ en: "", zh: "" }, { en: "", zh: "" }, { en: "", zh: "" }, { en: "", zh: "" }];
      const usedSet = new Set();
      let recPtr = 0;
      slot.moves = [0, 1, 2, 3].map((mi) => {
        const curEn = (curMoves[mi]?.en || "").trim();
        if (curEn && legalSet.has(curEn.toLowerCase()) && !usedSet.has(curEn.toLowerCase())) {
          usedSet.add(curEn.toLowerCase());
          return curMoves[mi];
        }
        while (recPtr < recMoves.length && usedSet.has((recMoves[recPtr].en || "").toLowerCase())) recPtr++;
        if (recPtr < recMoves.length) {
          const rm = recMoves[recPtr++];
          usedSet.add((rm.en || "").toLowerCase());
          return { id: rm.id || "", en: rm.en || "", zh: rm.zh || rm.en || "" };
        }
        return { id: "", en: "", zh: "" };
      });
      await updateSlotStats(idx);
    } else {
      slot.species_en = val; slot.species_zh = val;
    }
  } catch (_e) {
    slot.species_en = val; slot.species_zh = val;
  }
  renderEditorSlots();
}

function renderEditorSlots() {
  const grid = document.getElementById("tb-slots-grid");
  const tbFmt = document.getElementById("tb-format")?.value || "";
  const isChamp = isChampionsFmt(tbFmt);
  const maxPerStat = isChamp ? 32 : 252;
  const maxTotal = isChamp ? 66 : 510;
  const stepVal = isChamp ? 1 : 4;
  grid.innerHTML = state.editorSlots.map((s, idx) => {
    const evSum = STAT_KEYS.reduce((a, k) => a + Number(s.evs?.[k] || 0), 0);
    const evColor = evSum > maxTotal ? "#ef4444" : (evSum >= (isChamp ? 66 : 508) ? "#22c55e" : "#38bdf8");
    const spLabel = fmtPair(s.species_zh || trEntity("species", s.species_en), s.species_en) || L(`空槽位 #${idx + 1}`, `Empty Slot #${idx + 1}`);
    const itemDisp = fmtPair(s.item_zh || trEntity("items", s.item_en), s.item_en);
    const abDisp = fmtPair(s.ability_zh || trEntity("abilities", s.ability_en), s.ability_en);
    const mvs = s.moves || [];
    return `
      <div class="slot-editor" data-slot="${idx}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:8px;flex-wrap:wrap;">
          <div style="display:flex;align-items:center;gap:8px;">
            ${renderSprite(s.species_en, { size: 44, spriteId: s.sprite_id, teraType: s.tera_type_en })}
            <b style="color:var(--cyan);">#${idx + 1} ${escHtml(spLabel)}</b>
          </div>
          <div style="display:flex;align-items:center;gap:6px;">
            <span style="font-size:11.5px;color:${evColor};font-weight:700;">${isChamp ? "SP" : "EVs"}: ${evSum}/${maxTotal}</span>
            <button type="button" class="btn sm primary" data-tb-pick="species:${idx}">${T("btn_swap_mon")}</button>
            <button type="button" class="btn sm" data-slot-clear="${idx}" title="${T("btn_clear_slot")}">✖</button>
          </div>
        </div>
        <div class="form-row">
          <div>
            <label class="mon-meta">${T("lbl_species")}</label>
            ${renderPickButtonHtml(s.species_en ? spLabel : "", L("点击选择宝可梦", "Click to select Pokémon"), `data-tb-pick="species:${idx}"`)}
          </div>
          <div>
            <label class="mon-meta">${isChamp ? L("道具 / 超级石", "Item / Mega Stone") : T("lbl_item")}</label>
            ${renderPickButtonHtml(itemDisp, T("ph_pick_item"), `data-tb-pick="item:${idx}"`)}
          </div>
        </div>
        <div class="form-row">
          <div>
            <label class="mon-meta">${T("lbl_ability")}</label>
            ${renderPickButtonHtml(abDisp, T("ph_pick_ability"), `data-tb-pick="ability:${idx}"`)}
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
            <div>
              <label class="mon-meta">${isChamp ? L("全能手环", "Omni Ring") : T("lbl_tera")}</label>
              ${isChamp
                ? `<div class="pick-field-btn empty" style="cursor:default;opacity:0.85;"><span>🧬 ${L("超级进化制 (无太晶)", "Mega Mode (No Tera)")}</span></div>`
                : renderTeraSelectHtml(s.tera_type_en, `data-field="tera_type_en" style="width:100%;"`)
              }
            </div>
            <div>
              <label class="mon-meta">${T("lbl_nature")}</label>
              ${renderNatureSelectHtml(s.nature_en, `data-field="nature_en" style="width:100%;"`)}
            </div>
          </div>
        </div>
        <div class="mon-meta" style="margin-bottom:4px;">${T("lbl_moves")}</div>
        <div class="form-row">
          ${[0, 1, 2, 3].map((mi) => {
            const mvEn = mvs[mi]?.en || "";
            const mvDisp = mvEn ? trEntity("moves", mvEn) : "";
            return renderPickButtonHtml(mvDisp, `${T("ph_pick_move")} #${mi + 1}`, `data-tb-pick="move:${idx}:${mi}"`);
          }).join("")}
        </div>
        <div class="ev-grid">
          ${STAT_KEYS.map((sk) => `
            <div class="ev-cell">
              <div class="mon-meta">${STAT_LABELS[sk][state.lang]}</div>
              <input type="number" min="0" max="${maxPerStat}" step="${stepVal}" data-ev="${sk}" value="${s.evs?.[sk] || 0}" title="${isChamp ? "SP (0-32)" : "EV (0-252)"}" />
              ${isChamp
                ? `<div class="mon-meta" style="font-size:10px;margin-top:2px;">31IV</div>`
                : `<input type="number" min="0" max="31" data-iv="${sk}" value="${s.ivs?.[sk] ?? 31}" title="IV" style="margin-top:2px;color:#94a3b8;" />`
              }
              <div class="stat-badge" data-stat-out="${sk}">${s.stats_lv50?.[sk] || "--"}</div>
            </div>
          `).join("")}
        </div>
      </div>
    `;
  }).join("");

  grid.querySelectorAll("[data-tb-pick]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [kind, idxStr, miStr] = btn.dataset.tbPick.split(":");
      const idx = Number(idxStr), mi = miStr !== undefined ? Number(miStr) : -1;
      const slot = state.editorSlots[idx];
      if (!slot) return;
      const spLbl = fmtPair(slot.species_zh || trEntity("species", slot.species_en), slot.species_en) || `#${idx + 1}`;
      if (kind === "species") {
        openCatalogPicker("species", { title: L(`🔄 更换槽位 #${idx + 1} 宝可梦`, `🔄 Swap Slot #${idx + 1} Pokémon`), battleFormat: tbFmt, allowClear: true }, (val) => replaceEditorSlotSpecies(idx, val));
      } else if (kind === "item") {
        openCatalogPicker("item", { title: L(`🎒 选择道具 — ${spLbl}`, `🎒 Select Item — ${spLbl}`), battleFormat: tbFmt, allowClear: true }, (val) => {
          slot.item_en = val; slot.item_zh = val ? trEntity("items", val) : ""; renderEditorSlots();
        });
      } else if (kind === "ability") {
        openCatalogPicker("ability", { title: L(`✨ 选择特性 — ${spLbl}`, `✨ Select Ability — ${spLbl}`), species: slot.species_en, battleFormat: tbFmt, allowClear: false }, (val) => {
          slot.ability_en = val; slot.ability_zh = val ? trEntity("abilities", val) : ""; renderEditorSlots();
        });
      } else if (kind === "move") {
        openCatalogPicker("move", { title: L(`⚔️ 选择招式 #${mi + 1} — ${spLbl}`, `⚔️ Select Move #${mi + 1} — ${spLbl}`), species: slot.species_en, battleFormat: tbFmt, allowClear: true }, (val) => {
          if (!slot.moves) slot.moves = [{ en: "", zh: "" }, { en: "", zh: "" }, { en: "", zh: "" }, { en: "", zh: "" }];
          slot.moves[mi] = { id: normKey(val), en: val, zh: val ? trEntity("moves", val) : "" };
          renderEditorSlots();
        });
      }
    });
  });

  grid.querySelectorAll("[data-slot-clear]").forEach((btn) => {
    btn.addEventListener("click", () => clearEditorSlot(Number(btn.dataset.slotClear)));
  });

  grid.querySelectorAll(".slot-editor").forEach((card) => {
    const idx = Number(card.dataset.slot);
    const slot = state.editorSlots[idx];
    card.querySelectorAll("[data-field]").forEach((inp) => {
      inp.addEventListener("change", async () => {
        const f = inp.dataset.field;
        slot[f] = inp.value.trim();
        if (f === "tera_type_en") slot.tera_type_zh = trEntity("types", slot[f]);
        if (f === "nature_en") slot.nature_zh = trEntity("natures", slot[f]);
        await updateSlotStats(idx);
        renderEditorSlots();
      });
    });
    card.querySelectorAll("[data-ev]").forEach((inp) => {
      inp.addEventListener("change", async () => {
        slot.evs[inp.dataset.ev] = Math.max(0, Math.min(maxPerStat, Number(inp.value) || 0));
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
  const tbFmt = document.getElementById("tb-format")?.value || "";
  try {
    const res = await api("/api/stats/lv50", {
      method: "POST",
      body: JSON.stringify({ species: s.species_en, evs: s.evs, ivs: s.ivs, nature: s.nature_en || "Serious", level: 50, battle_format: tbFmt }),
    });
    s.stats_lv50 = res.stats;
  } catch (_e) {}
}

document.getElementById("tb-format").addEventListener("change", async () => {
  await Promise.all(state.editorSlots.map((_, i) => updateSlotStats(i)));
  renderEditorSlots();
});

document.getElementById("btn-tb-toggle-paste").addEventListener("click", () => {
  const d = document.getElementById("tb-paste-drawer");
  d.style.display = d.style.display === "none" ? "block" : "none";
});
document.getElementById("btn-tb-import-paste").addEventListener("click", async () => {
  try {
    const res = await api("/api/teams/parse", { method: "POST", body: JSON.stringify({ paste: document.getElementById("tb-paste-text").value, battle_format: document.getElementById("tb-format").value }) });
    state.editorSlots = res.slots;
    renderEditorSlots();
  } catch (err) { alert(L("解析文本失败: ", "Paste parse failed: ") + err.message); }
});
document.getElementById("btn-tb-export-paste").addEventListener("click", async () => {
  const res = await api("/api/teams/export", { method: "POST", body: JSON.stringify({ slots: state.editorSlots, battle_format: document.getElementById("tb-format").value }) });
  document.getElementById("tb-paste-text").value = res.paste;
});
document.getElementById("btn-tb-validate").addEventListener("click", async () => {
  const banner = document.getElementById("tb-validate-banner");
  banner.style.display = "block";
  banner.innerHTML = L("⏳ 正在调用本地 Showdown TeamValidator 校验...", "⏳ Validating with local Showdown TeamValidator...");
  try {
    const res = await api("/api/teams/validate", {
      method: "POST",
      body: JSON.stringify({ slots: state.editorSlots, battle_format: document.getElementById("tb-format").value }),
    });
    if (res.valid) {
      banner.innerHTML = `<span class="val-pos">✅ ${L(`校验通过！完全符合 ${res.format} 官方规则。`, `Valid! Team passes all ${res.format} rules.`)}</span>`;
    } else {
      banner.innerHTML = `<div class="val-neg">❌ ${L(`未通过 ${res.format} 规则校验：`, `Validation failed for ${res.format}:`)}</div><ul>${res.errors.map((e) => `<li>${escHtml(e)}</li>`).join("")}</ul>`;
    }
  } catch (err) {
    banner.innerHTML = `<span class="val-neg">${escHtml(err.message)}</span>`;
  }
});

async function saveCurrentEditorTeam() {
  const nameZh = document.getElementById("tb-name-zh").value.trim() || L("自定义VGC阵容", "Custom VGC Team");
  const nameEn = document.getElementById("tb-name-en").value.trim() || nameZh;
  const tbFmt = document.getElementById("tb-format")?.value || "";
  const res = await api("/api/teams/save", { method: "POST", body: JSON.stringify({ name_zh: nameZh, name_en: nameEn, slots: state.editorSlots, battle_format: tbFmt }) });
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
    banner.innerHTML = `<span class="val-pos">💾 ${L(`已保存阵容「${saved.name_zh}」，现可直接用于模拟对战与场景推演！`, `Saved team "${saved.name_en}"! Ready for L1/L2/L3 simulation.`)}</span>`;
  } catch (err) { alert(L("保存失败: ", "Save failed: ") + err.message); }
});

document.getElementById("btn-tb-battle").addEventListener("click", async () => {
  try {
    const saved = await saveCurrentEditorTeam();
    document.getElementById("sim-p1-team").value = saved.team_id;
    renderSimTeamsStrip();
    document.querySelector('[data-tab="sim"]').click();
    document.getElementById("btn-sim-start").click();
  } catch (err) { alert(L("启动失败: ", "Start failed: ") + err.message); }
});

// --- TAB 6: Live PlayShowdown In-Game Bridge ---
function renderLiveSnapshot(an) {
  state.liveData = an;
  document.getElementById("live-room-title").textContent = `📡 ${L("实时房间", "Live Room")}: ${an.room_id || an.battle_tag} · Turn ${an.turn} (${an.phase}) · ${an.timestamp || ""}`;
  const wpEl = document.getElementById("live-winprob-badge");
  wpEl.textContent = `${L("胜率", "Win")} ${(an.win_prob * 100).toFixed(1)}%`;
  wpEl.className = `pill ${an.win_prob >= 0.5 ? "ok" : "warn"}`;
  document.getElementById("live-board-container").innerHTML = renderBoardHtml(an);
  document.getElementById("live-recs-container").innerHTML = renderRecsHtml(an, false);
  const lrBox = document.getElementById("live-reasoning-box");
  if (lrBox) lrBox.innerHTML = renderReasoningHtml(an);
  renderGameTheorySummary(an.game_theory, "live-gt-summary");
  document.getElementById("live-heatmap-container").innerHTML = renderHeatmapHtml(an);
  document.getElementById("live-pv-box").innerHTML = renderPvHtml(an);
  document.getElementById("live-audit-box").innerHTML = renderAuditHtml(an);
}

function connectLiveWs() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
  const badge = document.getElementById("live-ws-status");
  ws.onopen = () => { badge.textContent = `WebSocket: 🟢 ${L("实时监听中", "Connected")}`; badge.className = "pill ok"; };
  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === "live_analysis" && msg.data) renderLiveSnapshot(msg.data);
    if (msg.type === "rooms_snapshot" && msg.latest) {
      const keys = Object.keys(msg.latest);
      if (keys.length) renderLiveSnapshot(msg.latest[keys[keys.length - 1]]);
    }
  };
  ws.onclose = () => {
    badge.textContent = `WebSocket: ${L("重连中...", "Reconnecting...")}`; badge.className = "pill warn";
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
  } catch (err) { alert(L("实时协议解析失败: ", "Live parse failed: ") + err.message); }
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
      name: "Player", id: "p1",
      pokemon: [
        { ident: "p1: Miraidon", details: "Miraidon, L50", condition: "176/176", active: true, stats: { atk: 94, def: 120, spa: 187, spd: 135, spe: 205 }, moves: ["electrodrift", "dracometeor", "dazzlinggleam", "voltswitch"], baseAbility: "hadronengine", item: "choicespecs", teraType: "Fairy" },
        { ident: "p1: Whimsicott", details: "Whimsicott, L50, M", condition: "167/167", active: true, stats: { atk: 64, def: 106, spa: 97, spd: 95, spe: 184 }, moves: ["tailwind", "moonblast", "encore", "lightscreen"], baseAbility: "prankster", item: "covertcloak", teraType: "Dark" },
        { ident: "p1: Iron Hands", details: "Iron Hands, L50", condition: "239/239", active: false, stats: { atk: 201, def: 129, spa: 63, spd: 119, spe: 71 }, moves: ["fakeout", "drainpunch", "wildcharge", "heavyslam"], baseAbility: "quarkdrive", item: "assaultvest", teraType: "Bug" },
        { ident: "p1: Chi-Yu", details: "Chi-Yu, L50", condition: "131/131", active: false, stats: { atk: 76, def: 100, spa: 205, spd: 140, spe: 152 }, moves: ["heatwave", "darkpulse", "overheat", "snarl"], baseAbility: "beadsofruin", item: "choicescarf", teraType: "Ghost" },
      ],
    },
  };
  const demoChunk = [
    "|player|p1|Player|1|", "|player|p2|Opponent|2|", "|gametype|doubles", "|gen|9", "|tier|[Gen 9] VGC 2025 Reg I",
    "|poke|p1|Miraidon, L50|", "|poke|p1|Whimsicott, L50, M|", "|poke|p1|Iron Hands, L50|", "|poke|p1|Chi-Yu, L50|",
    "|poke|p2|Tornadus, L50, M|", "|poke|p2|Incineroar, L50, M|", "|poke|p2|Calyrex-Shadow, L50|", "|poke|p2|Rillaboom, L50, M|",
    "|start", "|switch|p1a: Miraidon|Miraidon, L50|176/176", "|switch|p1b: Whimsicott|Whimsicott, L50, M|167/167",
    "|switch|p2a: Tornadus|Tornadus, L50, M|100/100", "|switch|p2b: Incineroar|Incineroar, L50, M|100/100",
    "|-fieldstart|move: Electric Terrain|[from] ability: Hadron Engine|[of] p1a: Miraidon", "|turn|1", `|request|${JSON.stringify(sampleReq)}`,
  ].join("\n");
  try {
    const an = await api("/api/live/ingest", { method: "POST", body: JSON.stringify({ room_id: "demo-vgc-live", username: "Player", raw_chunk: demoChunk, reset: true }) });
    renderLiveSnapshot(an);
  } catch (err) { alert(err.message); }
});

// --- TAB 4: COMPLETE POKEDEX, MOVES, ITEMS, ABILITIES, TYPE CHART, FORMATS & TEAMS HUB ---
function statBarColor(val) {
  if (val >= 120) return "#22c55e";
  if (val >= 90) return "#38bdf8";
  if (val >= 65) return "#facc15";
  return "#f97316";
}

function renderDexSummary() {
  const s = state.dbSummary;
  if (!s) return;
  const c = s.counts || {};
  const el = document.getElementById("dex-db-stats");
  if (el) {
    el.textContent = L(
      `SQLite v${s.schema_version} (${s.size_kb} KB) · ${c.pokemon || 0} 宝可梦 (Champions ${c.pokemon_champions_md || 0} / 新Mega ${c.pokemon_champions_new_megas || 0}) · ${c.moves || 0} 招式 · ${c.items || 0} 道具 · ${c.abilities || 0} 特性 · ${c.formats || 0} 规则 · ${c.teams || 0} 阵容`,
      `SQLite v${s.schema_version} (${s.size_kb} KB) · ${c.pokemon || 0} Pokémon (Champions ${c.pokemon_champions_md || 0} / New Megas ${c.pokemon_champions_new_megas || 0}) · ${c.moves || 0} Moves · ${c.items || 0} Items · ${c.abilities || 0} Abilities · ${c.formats || 0} Formats · ${c.teams || 0} Teams`
    );
  }
  const srcBox = document.getElementById("dex-sources-list");
  if (srcBox && s.external_sources) {
    srcBox.innerHTML = `
      <table class="heatmap"><thead><tr>
        <th style="text-align:left;">${L("数据库 / 生态项目", "Database / Ecosystem")}</th>
        <th style="text-align:left;">${L("覆盖内容", "Coverage")}</th>
        <th style="text-align:left;">${L("数据格式 / 本地落盘", "Format / Local Path")}</th>
        <th>${L("状态", "Status")}</th>
      </tr></thead>
      <tbody>${s.external_sources.map((src) => `
        <tr>
          <td style="text-align:left;"><b><a href="${src.url}" target="_blank" style="color:var(--cyan);">${escHtml(src.name)}</a></b></td>
          <td style="text-align:left;">${escHtml(state.lang === "en" ? (src.scope_en || src.scope) : src.scope)}</td>
          <td style="text-align:left;color:var(--muted);">${escHtml(src.format)}</td>
          <td><span class="tag-chip ${src.status.includes("已内置") ? "green" : "purple"}">${escHtml(state.lang === "en" ? (src.status_en || src.status) : src.status)}</span></td>
        </tr>
      `).join("")}</tbody></table>
    `;
  }
}

async function loadDexSummary() {
  try {
    state.dbSummary = await api("/api/db/summary");
    renderDexSummary();
  } catch (_e) {}
}

async function searchDexPokemon() {
  const q = document.getElementById("dex-poke-q").value.trim();
  const tf = document.getElementById("dex-poke-type").value;
  const gen = document.getElementById("dex-poke-gen").value || 0;
  const cat = document.getElementById("dex-poke-cat").value;
  const sort = document.getElementById("dex-poke-sort").value;
  const res = await api(`/api/db/pokemon?q=${encodeURIComponent(q)}&type_filter=${encodeURIComponent(tf)}&gen_filter=${encodeURIComponent(gen)}&category=${encodeURIComponent(cat)}&sort=${encodeURIComponent(sort)}&limit=48`);
  document.getElementById("dex-poke-count").textContent = L(`共匹配 ${res.total} 只（显示前 ${res.items.length} 只）`, `${res.total} matched (showing ${res.items.length})`);
  const grid = document.getElementById("dex-poke-grid");
  grid.innerHTML = res.items.map((p) => {
    const typesHtml = p.types_en.map((te, i) => typeBadgeHtml(te, p.types_zh[i])).join("");
    const roleTag = p.is_champions_new_mega ? `<span class="tag-chip purple">🌟 ${L("冠军新Mega", "Champions Mega")}</span>`
      : (p.is_mega ? `<span class="tag-chip blue">🧬 Mega</span>`
      : (p.is_restricted ? `<span class="tag-chip red">${L("一级神", "Restricted")}</span>`
      : (p.is_paradox ? `<span class="tag-chip purple">${L("悖论种", "Paradox")}</span>`
      : (p.is_sublegend ? `<span class="tag-chip amber">${L("二级神", "Sub-Legend")}</span>` : ""))));
    const champBadge = p.is_champions_legal
      ? `<span class="tag-chip green">⚡ ${L("冠军M-D", "Reg M-D")}${p.champions_tier ? ` · ${escHtml(p.champions_tier)}` : ""}</span>`
      : "";
    const abText = (p.abilities || []).map((a) => `${fmtPair(a.zh, a.en)}${a.is_hidden ? L("[梦]", "[HA]") : ""}`).join(" / ");
    const genus = fmtPair(p.genus_zh, p.genus_en);
    const spT = p.speed_tiers || {};
    const cSpT = p.champions_speed_tiers || {};
    return `
      <div class="dex-card">
        <div class="dex-poke-head">
          ${renderSprite(p.name_en, { size: 60, spriteId: p.sprite_id, types: p.types_en })}
          <div style="flex:1;min-width:0;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;">
              <b>#${String(p.num).padStart(4, "0")} ${escHtml(fmtPair(p.name_zh, p.name_en))}</b>
              <span class="tag-chip blue">BST ${p.bst}</span>
            </div>
            <div style="margin:3px 0;">${typesHtml}${roleTag}${champBadge}<span class="tag-chip">Gen ${p.gen || 9}</span></div>
            ${genus ? `<div class="mon-meta">${escHtml(genus)} · ${p.heightm}m / ${p.weightkg}kg</div>` : ""}
            <div class="mon-meta" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${escHtml(abText)}">${T("lbl_ability")}: ${escHtml(abText)}</div>
          </div>
        </div>
        ${STAT_KEYS.map((sk) => {
          const v = p.stats[sk];
          return `<div class="stat-mini-row">
            <span class="mon-meta">${STAT_LABELS[sk][state.lang]}</span>
            <b>${v}</b>
            <div class="stat-mini-bar"><div class="stat-mini-fill" style="width:${Math.min(100, Math.round(v / 200 * 100))}%;background:${statBarColor(v)};"></div></div>
          </div>`;
        }).join("")}
        ${spT.max_plus ? `<div class="mon-meta" style="margin-top:4px;">Lv.50 ${STAT_LABELS.spe[state.lang]}: ${spT.min_0iv} (${L("0速", "0IV")}) / ${spT.max_252ev} (${L("满速", "252/32SP")}) / <b>${cSpT.max_plus || spT.max_plus}</b> (${L("极速", "Max+")})</div>` : ""}
        <div style="display:flex;gap:6px;margin-top:8px;">
          <button class="btn sm" data-dex-detail="${escHtml(p.id)}">📖 ${L("完整图鉴与技能池", "Full Dex & Learnset")}</button>
          <button class="btn sm primary" data-dex-add="${escHtml(p.name_en)}">➕ ${L("加入配队", "Add to Team")}</button>
        </div>
      </div>
    `;
  }).join("");

  grid.querySelectorAll("[data-dex-detail]").forEach((btn) => {
    btn.addEventListener("click", () => showDexPokemonDetail(btn.dataset.dexDetail));
  });
  grid.querySelectorAll("[data-dex-add]").forEach((btn) => {
    btn.addEventListener("click", () => addSpeciesToTeamBuilder(btn.dataset.dexAdd));
  });
}

let lastDetailPokeId = null;

async function showDexPokemonDetail(pokeId) {
  lastDetailPokeId = pokeId;
  const box = document.getElementById("dex-poke-detail");
  box.style.display = "block";
  box.innerHTML = L("⏳ 加载完整宝可梦档案与全量 Gen 9 招式池...", "⏳ Loading complete Pokémon profile & full Gen 9 learnset...");
  const d = await api(`/api/db/pokemon/${encodeURIComponent(pokeId)}`);
  state.pokemonDetailCache[normKey(d.name_en)] = d;

  const typesHtml = d.types_en.map((te, i) => typeBadgeHtml(te, d.types_zh[i])).join("");
  const flavor = state.lang === "en" ? (d.flavor_en || d.flavor_zh) : (d.flavor_zh || d.flavor_en);
  const genus = fmtPair(d.genus_zh, d.genus_en);
  const eggs = (d.egg_groups || []).map((e) => fmtPair(e.zh, e.en)).join(" / ");
  const gr = d.gender_ratio || {};
  const genderStr = gr.N ? L("无性别", "Genderless") : `♂ ${Math.round((gr.M || 0) * 100)}% / ♀ ${Math.round((gr.F || 0) * 100)}%`;
  const spT = d.speed_tiers || {};
  const cSpT = d.champions_speed_tiers || {};
  const wk = d.weaknesses || {};
  const mkWkRow = (lbl, list, cls) => list?.length ? `<div style="margin-bottom:4px;"><span class="tag-chip ${cls}">${lbl}</span> ${list.map((t) => typeBadgeHtml(t.en, t.zh)).join("")}</div>` : "";
  const champStatusHtml = [
    d.is_champions_new_mega ? `<span class="tag-chip purple">🌟 ${L("宝可梦冠军新超级进化", "Champions New Mega")}</span>` : (d.is_mega ? `<span class="tag-chip blue">🧬 ${L("超级进化", "Mega Evolution")}</span>` : ""),
    d.is_champions_legal ? `<span class="tag-chip green">⚡ ${L("宝可梦冠军 Reg M-D 可用", "Champions Reg M-D Legal")}${d.champions_tier ? ` (${escHtml(d.champions_tier)})` : ""}</span>` : "",
    d.is_champions_regmb_legal ? `<span class="tag-chip blue">🏆 ${L("2026世锦赛 M-B 可用", "Worlds Reg M-B Legal")}</span>` : "",
  ].filter(Boolean).join(" ");
  const hasChampLs = d.is_champions_legal && Array.isArray(d.champions_learnset) && d.champions_learnset.length > 0;
  const activeLs = hasChampLs ? d.champions_learnset : d.learnset;

  const evoChips = [];
  if (d.prevo_en) evoChips.push(`<span class="dex-link-chip" data-jump-poke="${escHtml(d.prevo_en)}">⬅ ${escHtml(fmtPair(d.prevo_zh, d.prevo_en))}</span>`);
  evoChips.push(`<span class="tag-chip blue">${escHtml(fmtPair(d.name_zh, d.name_en))}</span>`);
  (d.evos || []).forEach((ev) => evoChips.push(`<span class="dex-link-chip" data-jump-poke="${escHtml(ev.id)}">➡ ${escHtml(fmtPair(ev.zh, ev.en))}</span>`));

  const formeChips = (d.other_formes || []).map((of) => `<span class="dex-link-chip" data-jump-poke="${escHtml(of.id)}">${escHtml(fmtPair(of.zh, of.en))}</span>`).join("");

  box.innerHTML = `
    <div class="card-title">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        ${renderSprite(d.name_en, { size: 64, spriteId: d.sprite_id, types: d.types_en })}
        <div>
          <div style="font-size:15px;">#${String(d.num).padStart(4, "0")} <b>${escHtml(fmtPair(d.name_zh, d.name_en))}</b> ${typesHtml} <span class="tag-chip">Gen ${d.gen}</span> ${champStatusHtml}</div>
          <div class="mon-meta" style="margin-top:3px;">${escHtml(genus)} · BST <b>${d.bst}</b> · ${d.heightm}m / ${d.weightkg}kg · ${L("颜色", "Color")}: ${escHtml(fmtPair(d.color_zh, d.color_en))} · ${L("蛋群", "Egg")}: ${escHtml(eggs)} · ${genderStr}</div>
        </div>
      </div>
      <button class="btn sm" id="btn-close-poke-detail">${T("btn_close")}</button>
    </div>

    ${flavor ? `<div class="dex-flavor-box">📜 ${escHtml(flavor)}</div>` : ""}

    <div class="dex-detail-grid">
      <div class="dex-detail-box">
        <div style="font-weight:700;color:var(--cyan);margin-bottom:5px;">🛡️ ${L("属性防御相性 (弱点与抗性)", "Defensive Type Matchups")}</div>
        ${mkWkRow(L("4× 极弱", "4× Weak"), wk["4x"], "red")}
        ${mkWkRow(L("2× 弱点", "2× Weak"), wk["2x"], "amber")}
        ${mkWkRow(L("0.5× 抵抗", "0.5× Resist"), wk["0.5x"], "green")}
        ${mkWkRow(L("0.25× 极抗", "0.25× Resist"), wk["0.25x"], "blue")}
        ${mkWkRow(L("0× 免疫", "0× Immune"), wk["0x"], "purple")}
      </div>

      <div class="dex-detail-box">
        <div style="font-weight:700;color:var(--cyan);margin-bottom:5px;">⚡ ${L("Lv.50 速度线 (朱紫 EV / 冠军 SP)", "Lv.50 Speed Tiers (S/V EV & Champions SP)")}</div>
        <div class="mon-meta" style="line-height:1.7;">
          • ${L("最慢减性格 (0IV / 0SP)", "Min Negative (0IV / 0SP)")}: <b>${spT.min_0iv || "-"}</b> / <b>${cSpT.min_0sp || "-"}</b><br/>
          • ${L("无投入平性格 (0EV / 0SP)", "Neutral (0EV / 0SP)")}: <b>${spT.neutral_0ev || "-"}</b> / <b>${cSpT.neutral_0sp || "-"}</b><br/>
          • ${L("满速平性格 (252EV / 32SP)", "Max Neutral (252EV / 32SP)")}: <b>${spT.max_252ev || "-"}</b> / <b>${cSpT.max_32sp || "-"}</b><br/>
          • ${L("极速加性格 (252+ / 32SP+)", "Max Positive (252+ / 32SP+)")}: <b style="color:#4ade80;">${spT.max_plus || "-"}</b><br/>
          • ${L("极速讲究围巾 / +1速度", "Max +1 / Choice Scarf")}: <b style="color:#c4b5fd;">${spT.scarf_max || "-"}</b>
        </div>
      </div>

      <div class="dex-detail-box">
        <div style="font-weight:700;color:var(--cyan);margin-bottom:5px;">🧬 ${L("特性、进化链与形态", "Abilities, Evolution & Formes")}</div>
        <div style="margin-bottom:5px;">
          <b>${T("lbl_ability")}:</b> ${(d.abilities || []).map((a) => `<span class="tag-chip ${a.is_hidden ? "purple" : ""}">${escHtml(fmtPair(a.zh, a.en))}${a.is_hidden ? L("(梦特)", "(HA)") : ""}</span>`).join(" ")}
        </div>
        <div style="margin-bottom:5px;"><b>${L("进化链", "Evolution")}:</b> ${evoChips.join(" ")} ${d.evo_condition ? `<span class="mon-meta">(${escHtml(d.evo_condition)})</span>` : ""}</div>
        ${formeChips ? `<div style="margin-bottom:5px;"><b>${L("其他形态", "Formes")}:</b> ${formeChips}</div>` : ""}
        ${d.required_items?.length ? `<div><b>${L("形态道具 / 超级石", "Required Item / Mega Stone")}:</b> ${d.required_items.map((i) => `<span class="tag-chip amber">🧬 ${escHtml(fmtPair(i.zh, i.en))}</span>`).join(" ")}</div>` : ""}
      </div>
    </div>

    <div class="mon-meta" style="margin-bottom:6px;">
      ${hasChampLs
        ? L(`⚡ 宝可梦冠军专属合法招式池（共 ${activeLs.length} 个；朱紫技能池 ${d.learnset.length} 个）：`, `⚡ Pokémon Champions Legal Learnset (${activeLs.length} moves; Gen 9 S/V learnset: ${d.learnset.length}):`)
        : L(`完整 Gen 9 合法招式池（共 ${activeLs.length} 个，VGC 高频招式已置顶，悬停可看说明）：`, `Complete Gen 9 Legal Learnset (${activeLs.length} moves, VGC staples pinned; hover for description):`)
      }
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:5px;max-height:210px;overflow-y:auto;">
      ${activeLs.map((m) => {
        const mDesc = state.lang === "en" ? (m.short_desc_en || "") : (m.short_desc_zh || m.short_desc_en || "");
        const bp = hasChampLs ? (m.champions_bp ?? m.base_power) : m.base_power;
        return `<span class="tag-chip" style="background:var(--card-2);border:1px solid ${m.vgc_common ? "#38bdf8" : "#334155"};padding:3px 7px;" title="${escHtml(mDesc)}">
          ${typeBadgeHtml(m.type_en, m.type_zh)} ${escHtml(fmtPair(m.name_zh, m.name_en))} (${bp || T("opt_cat_stat")})
        </span>`;
      }).join("")}
    </div>
  `;

  box.querySelector("#btn-close-poke-detail").addEventListener("click", () => {
    box.style.display = "none"; lastDetailPokeId = null;
  });
  box.querySelectorAll("[data-jump-poke]").forEach((el) => {
    el.addEventListener("click", () => showDexPokemonDetail(el.dataset.jumpPoke));
  });
  box.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function addSpeciesToTeamBuilder(speciesEn) {
  if (!state.editorSlots.length && state.teams.length) loadTeamIntoEditor(state.teams[0].team_id);
  const sel = document.getElementById("dex-target-slot");
  let targetIdx;
  if (sel && sel.value !== "auto") targetIdx = Number(sel.value);
  else { targetIdx = state.editorSlots.findIndex((s) => !s.species_en); if (targetIdx < 0) targetIdx = 5; }
  await replaceEditorSlotSpecies(targetIdx, speciesEn);
  document.querySelector('[data-tab="builder"]').click();
}

async function searchDexMoves() {
  const q = document.getElementById("dex-move-q").value.trim();
  const tf = document.getElementById("dex-move-type").value;
  const cat = document.getElementById("dex-move-cat").value;
  const tag = document.getElementById("dex-move-tag").value;
  const res = await api(`/api/db/moves?q=${encodeURIComponent(q)}&type_filter=${encodeURIComponent(tf)}&category=${encodeURIComponent(cat)}&tag=${encodeURIComponent(tag)}&limit=80`);
  document.getElementById("dex-move-count").textContent = L(`共匹配 ${res.total} 个招式（显示前 ${res.items.length} 个）`, `${res.total} moves matched (showing ${res.items.length})`);
  const catBadge = (c) => c === "Physical" ? `<span class="tag-chip red">${T("opt_cat_phys")}</span>` : (c === "Special" ? `<span class="tag-chip blue">${T("opt_cat_spec")}</span>` : `<span class="tag-chip">${T("opt_cat_stat")}</span>`);
  document.getElementById("dex-move-table").innerHTML = `
    <table class="heatmap">
      <thead><tr>
        <th style="text-align:left;">${L("招式名称", "Move")}</th>
        <th>${L("属性", "Type")}</th>
        <th>${L("分类", "Cat")}</th>
        <th>${L("威力", "Power")}</th>
        <th>${L("命中", "Acc")}</th>
        <th>PP</th>
        <th>${L("优先度", "Prio")}</th>
        <th>${L("机制标签", "Tags")}</th>
        <th style="text-align:left;">${L("对战效果说明", "Description")}</th>
      </tr></thead>
      <tbody>${res.items.map((m) => `
        <tr>
          <td style="text-align:left;font-weight:700;">${escHtml(fmtPair(m.name_zh, m.name_en))}</td>
          <td>${typeBadgeHtml(m.type_en, m.type_zh)}</td>
          <td>${catBadge(m.category)}</td>
          <td><b>${m.base_power || "-"}</b></td>
          <td>${m.accuracy}%</td>
          <td>${m.pp}</td>
          <td>${m.priority !== 0 ? `<b>${m.priority > 0 ? "+" : ""}${m.priority}</b>` : "0"}</td>
          <td>
            ${m.is_champions_changed ? `<span class="tag-chip purple">⚡ ${escHtml(state.lang === "en" ? (m.champions_note_en || "Champions") : (m.champions_note_zh || "冠军改动"))}</span>` : ""}
            ${m.vgc_common ? `<span class="tag-chip blue">VGC</span>` : ""}
            ${m.is_spread ? `<span class="tag-chip purple">${L("范围", "Spread")}</span>` : ""}
            ${m.is_protect ? `<span class="tag-chip green">${L("守住", "Protect")}</span>` : ""}
            ${m.is_speed_control ? `<span class="tag-chip amber">${L("控速", "Speed")}</span>` : ""}
            ${m.will_crit ? `<span class="tag-chip red">${L("必爆", "Crit")}</span>` : ""}
          </td>
          <td style="text-align:left;color:#cbd5e1;font-size:11.2px;">${escHtml(state.lang === "en" ? (m.short_desc_en || m.desc_en || "-") : (m.short_desc_zh || m.short_desc_en || "-"))}</td>
        </tr>
      `).join("")}</tbody>
    </table>
  `;
}

async function searchDexItems() {
  const q = document.getElementById("dex-item-q").value.trim();
  const cat = document.getElementById("dex-item-cat").value;
  const vgcOnly = document.getElementById("dex-item-vgc").checked;
  const champOnly = document.getElementById("dex-item-champ")?.checked || false;
  const res = await api(`/api/db/items?q=${encodeURIComponent(q)}&category=${encodeURIComponent(cat)}&vgc_only=${vgcOnly}&champions_only=${champOnly}&limit=100`);
  document.getElementById("dex-item-count").textContent = L(`共匹配 ${res.total} 件道具（显示前 ${res.items.length} 件）`, `${res.total} items matched (showing ${res.items.length})`);
  const catNames = { megastone: T("opt_item_mega"), choice: T("opt_item_choice"), defensive: T("opt_item_def"), offensive: T("opt_item_off"), berry: T("opt_item_berry"), other: T("opt_item_other") };
  document.getElementById("dex-item-grid").innerHTML = res.items.map((it) => `
    <div class="dex-card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;gap:4px;">
        <b>${it.is_mega_stone ? "🧬" : "🎒"} ${escHtml(fmtPair(it.name_zh, it.name_en))}</b>
        <div>${it.is_champions_legal ? `<span class="tag-chip green">⚡ ${L("冠军", "Champ")}</span>` : ""}${it.vgc_common ? `<span class="tag-chip blue">VGC</span>` : ""}<span class="tag-chip">${escHtml(catNames[it.category] || it.category)}</span></div>
      </div>
      ${it.mega_target_en ? `<div class="mon-meta" style="color:#c4b5fd;margin-bottom:4px;">➡ ${escHtml(fmtPair(it.mega_target_zh, it.mega_target_en))}</div>` : ""}
      <div class="mon-meta" style="color:#cbd5e1;line-height:1.45;">${escHtml(state.lang === "en" ? (it.short_desc_en || it.desc_en || "-") : (it.short_desc_zh || it.short_desc_en || "-"))}</div>
    </div>
  `).join("");
}

async function searchDexAbilities() {
  const q = document.getElementById("dex-ab-q").value.trim();
  const vgcOnly = document.getElementById("dex-ab-vgc").checked;
  const champNewOnly = document.getElementById("dex-ab-champ")?.checked || false;
  const res = await api(`/api/db/abilities?q=${encodeURIComponent(q)}&vgc_only=${vgcOnly}&champions_new_only=${champNewOnly}&limit=80`);
  document.getElementById("dex-ab-count").textContent = L(`共匹配 ${res.total} 个特性（显示前 ${res.items.length} 个）`, `${res.total} abilities matched (showing ${res.items.length})`);
  document.getElementById("dex-ab-grid").innerHTML = res.items.map((ab) => `
    <div class="dex-card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;gap:4px;">
        <b>✨ ${escHtml(fmtPair(ab.name_zh, ab.name_en))}</b>
        <div>${ab.is_champions_new ? `<span class="tag-chip purple">🌟 ${L("冠军新特性", "Champions New")}</span>` : ""}<span class="tag-chip ${ab.rating >= 4 ? "green" : (ab.rating >= 3 ? "blue" : "")}">${L("评级", "Rating")} ${Number(ab.rating || 0).toFixed(1)}</span></div>
      </div>
      <div class="mon-meta" style="color:#cbd5e1;line-height:1.45;">${escHtml(state.lang === "en" ? (ab.short_desc_en || ab.desc_en || "-") : (ab.short_desc_zh || ab.short_desc_en || "-"))}</div>
    </div>
  `).join("");
}

let cachedTypeChart = null;
async function loadDexTypeChart() {
  if (!cachedTypeChart) {
    const res = await api("/api/db/type-chart");
    cachedTypeChart = res.entries || [];
  }
  const types = [];
  const seen = new Set();
  const multMap = {};
  cachedTypeChart.forEach((e) => {
    if (!seen.has(e.atk_type_en)) { seen.add(e.atk_type_en); types.push({ en: e.atk_type_en, zh: e.atk_type_zh }); }
    multMap[`${e.atk_type_en}|${e.def_type_en}`] = Number(e.multiplier);
  });
  let html = `<table class="heatmap"><thead><tr><th style="min-width:86px;">${L("攻 \\ 防", "Atk \\ Def")}</th>`;
  types.forEach((t) => { html += `<th>${typeBadgeHtml(t.en, t.zh)}</th>`; });
  html += `</tr></thead><tbody>`;
  types.forEach((at) => {
    html += `<tr><td style="text-align:left;">${typeBadgeHtml(at.en, at.zh)}</td>`;
    types.forEach((dt) => {
      const m = multMap[`${at.en}|${dt.en}`] ?? 1;
      const cls = m === 2 ? "tc-cell-2" : (m === 0.5 ? "tc-cell-half" : (m === 0 ? "tc-cell-0" : ""));
      const txt = m === 2 ? "2×" : (m === 0.5 ? "½" : (m === 0 ? "0" : ""));
      html += `<td class="${cls}">${txt}</td>`;
    });
    html += `</tr>`;
  });
  html += `</tbody></table>`;
  document.getElementById("dex-typechart-box").innerHTML = html;
}

async function loadDexFormats() {
  const res = await api("/api/db/formats");
  const grid = document.getElementById("dex-formats-grid");
  grid.innerHTML = (res.formats || []).map((f) => `
    <div class="dex-card" style="${f.is_champions ? "border-color:#a855f7;" : ""}">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;gap:6px;flex-wrap:wrap;">
        <b>${f.is_champions ? "⚡" : "📜"} ${escHtml(fmtPair(f.name_zh, f.name_en))}</b>
        <div>
          ${f.is_champions ? `<span class="tag-chip purple">🧬 ${L("超级进化 · SP能力点", "Mega · SP Stats")}</span>` : `<span class="tag-chip blue">✦ ${L("太晶化 · EV努力值", "Tera · EV Stats")}</span>`}
          <span class="tag-chip">${f.picked_size === 4 ? L("VGC 6选4", "VGC 6-Pick-4") : `${f.picked_size}v${f.picked_size}`} · Lv.${f.level_cap}</span>
        </div>
      </div>
      <div class="mon-meta" style="margin-bottom:6px;">
        ID: <code>${escHtml(f.id)}</code> · ${L("可用宝可梦", "Legal Pool")}: <b>${f.legal_pokemon_count || "-"}</b>${f.legal_mega_count ? ` (${L("含超级进化", "incl. Megas")} <b>${f.legal_mega_count}</b>)` : ""} · ${L("一级神上限", "Restricted Cap")}: <b>${f.restricted_limit}</b> · ${f.ots_default ? L("默认 OTS", "Default OTS") : L("默认 CTS", "Default CTS")}
      </div>
      <div style="font-size:11.8px;color:#cbd5e1;margin-bottom:6px;line-height:1.45;">${escHtml(fmtPair(f.summary_zh, f.summary_en))}</div>
      <div class="mon-meta" style="margin-bottom:8px;">${L("条款", "Ruleset")}: ${(f.ruleset || []).slice(0, 6).join(" · ")}${f.banlist?.length ? ` | ${L("禁表", "Bans")} ${f.banlist.length}` : ""}</div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <button class="btn sm primary" data-fmt-sim="${escHtml(f.id)}">⚔️ ${L("用于单场模拟 (L2)", "Use in Battle Sim (L2)")}</button>
        <button class="btn sm purple" data-fmt-meta="${escHtml(f.id)}">🌐 ${L("用于环境探索 (L3)", "Use in Meta (L3)")}</button>
        <button class="btn sm success" data-fmt-tb="${escHtml(f.id)}">🛠️ ${L("用于配队校验", "Use in Builder")}</button>
      </div>
    </div>
  `).join("");

  grid.querySelectorAll("[data-fmt-sim]").forEach((b) => {
    b.addEventListener("click", () => {
      const sel = document.getElementById("sim-format");
      if (![...sel.options].some((o) => o.value === b.dataset.fmtSim)) sel.add(new Option(b.dataset.fmtSim, b.dataset.fmtSim));
      sel.value = b.dataset.fmtSim;
      document.querySelector('[data-tab="sim"]').click();
    });
  });
  grid.querySelectorAll("[data-fmt-meta]").forEach((b) => {
    b.addEventListener("click", () => {
      const sel = document.getElementById("meta-format");
      if (![...sel.options].some((o) => o.value === b.dataset.fmtMeta)) sel.add(new Option(b.dataset.fmtMeta, b.dataset.fmtMeta));
      sel.value = b.dataset.fmtMeta;
      document.querySelector('[data-tab="meta"]').click();
    });
  });
  grid.querySelectorAll("[data-fmt-tb]").forEach((b) => {
    b.addEventListener("click", async () => {
      const sel = document.getElementById("tb-format");
      if (![...sel.options].some((o) => o.value === b.dataset.fmtTb)) sel.add(new Option(b.dataset.fmtTb, b.dataset.fmtTb));
      sel.value = b.dataset.fmtTb;
      await Promise.all(state.editorSlots.map((_, i) => updateSlotStats(i)));
      renderEditorSlots();
      document.querySelector('[data-tab="builder"]').click();
    });
  });
}

async function searchDexTeams() {
  const q = document.getElementById("dex-team-q").value.trim();
  const reg = document.getElementById("dex-team-reg").value;
  const res = await api(`/api/db/teams?q=${encodeURIComponent(q)}&regulation=${encodeURIComponent(reg)}`);
  const grid = document.getElementById("dex-teams-grid");
  grid.innerHTML = (res.teams || []).map((t) => `
    <div class="dex-card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:5px;">
        <b>🏆 ${escHtml(fmtPair(t.name_zh, t.name_en))}</b>
        <span class="tag-chip purple">${escHtml(t.regulation === "自定义" ? L("自定义", "Custom") : t.regulation)}</span>
      </div>
      ${renderMiniSpriteStrip(t.species, 44)}
      <div class="mon-meta" style="margin:6px 0;">${(t.species || []).map((s) => fmtPair(s.zh, s.en)).join(" · ")}</div>
      <div style="font-size:11.5px;color:#cbd5e1;margin-bottom:8px;">${escHtml(fmtPair(t.description_zh, t.description_en))}</div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <button class="btn sm primary" data-dbteam-p1="${escHtml(t.team_id)}">⚔️ ${L("设为 P1 开战", "Set P1")}</button>
        <button class="btn sm" data-dbteam-p2="${escHtml(t.team_id)}">🎯 ${L("设为 P2 对手", "Set P2")}</button>
        <button class="btn sm success" data-dbteam-edit="${escHtml(t.team_id)}">🛠️ ${L("导入配队", "Edit in Builder")}</button>
      </div>
    </div>
  `).join("");

  grid.querySelectorAll("[data-dbteam-p1]").forEach((b) => {
    b.addEventListener("click", () => {
      const tid = b.dataset.dbteamP1;
      document.getElementById("sim-p1-team").value = tid;
      const tObj = state.teams.find((x) => x.team_id === tid);
      const simFmt = document.getElementById("sim-format");
      if (tObj?.formats?.length && simFmt && [...simFmt.options].some((o) => o.value === tObj.formats[0])) {
        simFmt.value = tObj.formats[0];
      }
      renderSimTeamsStrip();
      document.querySelector('[data-tab="sim"]').click();
    });
  });
  grid.querySelectorAll("[data-dbteam-p2]").forEach((b) => {
    b.addEventListener("click", () => {
      document.getElementById("sim-p2-team").value = b.dataset.dbteamP2;
      renderSimTeamsStrip();
      document.querySelector('[data-tab="sim"]').click();
    });
  });
  grid.querySelectorAll("[data-dbteam-edit]").forEach((b) => {
    b.addEventListener("click", () => {
      loadTeamIntoEditor(b.dataset.dbteamEdit);
      document.querySelector('[data-tab="builder"]').click();
    });
  });
}

function refreshActiveDexTab() {
  const active = document.querySelector(".dex-tab-btn.active");
  if (!active) return;
  const t = active.dataset.dextab;
  if (t === "pokemon") { searchDexPokemon(); if (lastDetailPokeId) showDexPokemonDetail(lastDetailPokeId); }
  else if (t === "moves") searchDexMoves();
  else if (t === "items") searchDexItems();
  else if (t === "abilities") searchDexAbilities();
  else if (t === "typechart") loadDexTypeChart();
  else if (t === "formats") loadDexFormats();
  else if (t === "teams") searchDexTeams();
  else if (t === "sources") renderDexSummary();
}

document.querySelectorAll(".dex-tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".dex-tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".dex-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`dex-panel-${btn.dataset.dextab}`).classList.add("active");
    refreshActiveDexTab();
  });
});

document.getElementById("btn-dex-poke-search").addEventListener("click", searchDexPokemon);
document.getElementById("dex-poke-q").addEventListener("keydown", (e) => { if (e.key === "Enter") searchDexPokemon(); });
document.getElementById("dex-poke-type").addEventListener("change", searchDexPokemon);
document.getElementById("dex-poke-gen").addEventListener("change", searchDexPokemon);
document.getElementById("dex-poke-cat").addEventListener("change", searchDexPokemon);
document.getElementById("dex-poke-sort").addEventListener("change", searchDexPokemon);

document.getElementById("btn-dex-move-search").addEventListener("click", searchDexMoves);
document.getElementById("dex-move-q").addEventListener("keydown", (e) => { if (e.key === "Enter") searchDexMoves(); });
document.getElementById("dex-move-type").addEventListener("change", searchDexMoves);
document.getElementById("dex-move-cat").addEventListener("change", searchDexMoves);
document.getElementById("dex-move-tag").addEventListener("change", searchDexMoves);

document.getElementById("btn-dex-item-search").addEventListener("click", searchDexItems);
document.getElementById("dex-item-q").addEventListener("keydown", (e) => { if (e.key === "Enter") searchDexItems(); });
document.getElementById("dex-item-cat").addEventListener("change", searchDexItems);
document.getElementById("dex-item-vgc").addEventListener("change", searchDexItems);
document.getElementById("dex-item-champ")?.addEventListener("change", searchDexItems);

document.getElementById("btn-dex-ab-search").addEventListener("click", searchDexAbilities);
document.getElementById("dex-ab-q").addEventListener("keydown", (e) => { if (e.key === "Enter") searchDexAbilities(); });
document.getElementById("dex-ab-vgc").addEventListener("change", searchDexAbilities);
document.getElementById("dex-ab-champ")?.addEventListener("change", searchDexAbilities);

document.getElementById("btn-dex-team-search").addEventListener("click", searchDexTeams);
document.getElementById("dex-team-q").addEventListener("keydown", (e) => { if (e.key === "Enter") searchDexTeams(); });
document.getElementById("dex-team-reg").addEventListener("change", searchDexTeams);

document.getElementById("sim-p1-team").addEventListener("change", () => {
  const tid = document.getElementById("sim-p1-team").value;
  const tObj = state.teams.find((x) => x.team_id === tid);
  const simFmt = document.getElementById("sim-format");
  if (tObj?.formats?.length && simFmt && !tObj.formats.includes(simFmt.value) && [...simFmt.options].some((o) => o.value === tObj.formats[0])) {
    simFmt.value = tObj.formats[0];
  }
  renderSimTeamsStrip();
});
document.getElementById("sim-p2-team").addEventListener("change", renderSimTeamsStrip);

// --- Bootstrap ---
async function bootstrapApp() {
  applyStaticI18n();
  refreshStatus();
  await loadCoreMetadata();
  await Promise.all([loadFormatsFromDb(), refreshTeams(), loadScenarioPresets(), loadDexSummary()]);
  searchDexPokemon();
  connectLiveWs();
  setInterval(refreshStatus, 8000);
}
bootstrapApp();
