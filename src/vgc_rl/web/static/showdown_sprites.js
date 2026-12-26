/* Official Pokemon Showdown Pokedex Sprite Renderer
 * Displays official Showdown Pokedex artwork (https://play.pokemonshowdown.com/sprites/dex/<id>.png)
 * with Showdown HOME & local cache proxy fallback. No offline pixel-art sprites.
 */

(function () {
  const TYPE_COLORS = {
    electric: ["#facc15", "#eab308", "#38bdf8"],
    dragon: ["#6366f1", "#4338ca", "#c084fc"],
    fire: ["#f97316", "#dc2626", "#fde047"],
    water: ["#3b82f6", "#1d4ed8", "#67e8f9"],
    grass: ["#22c55e", "#15803d", "#bef264"],
    ice: ["#67e8f9", "#06b6d4", "#e0f2fe"],
    fighting: ["#dc2626", "#991b1b", "#fdba74"],
    poison: ["#a855f7", "#7e22ce", "#e879f9"],
    ground: ["#d97706", "#92400e", "#fde68a"],
    flying: ["#60a5fa", "#3b82f6", "#e2e8f0"],
    psychic: ["#ec4899", "#be185d", "#fbcfe8"],
    bug: ["#84cc16", "#4d7c0f", "#d9f99d"],
    rock: ["#a8a29e", "#78716c", "#e7e5e4"],
    ghost: ["#7c3aed", "#4c1d95", "#c4b5fd"],
    dark: ["#334155", "#0f172a", "#f43f5e"],
    steel: ["#94a3b8", "#475569", "#e2e8f0"],
    fairy: ["#f472b6", "#db2777", "#fce7f3"],
    normal: ["#cbd5e1", "#64748b", "#f8fafc"],
    stellar: ["#38bdf8", "#a855f7", "#fde047"],
  };

  let SPRITE_ID_MAP = {};

  function normId(name) {
    return String(name || "").toLowerCase().replace(/[^a-z0-9]/g, "");
  }

  function escapeAttr(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/"/g, "&quot;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function setSpriteMap(mapObj) {
    if (mapObj && typeof mapObj === "object") {
      SPRITE_ID_MAP = mapObj;
    }
  }

  function resolveSpriteId(speciesName) {
    const raw = String(speciesName || "").trim();
    if (!raw) return "";
    if (SPRITE_ID_MAP[raw]) return SPRITE_ID_MAP[raw];
    const low = raw.toLowerCase();
    if (SPRITE_ID_MAP[low]) return SPRITE_ID_MAP[low];
    const clean = normId(raw);
    if (SPRITE_ID_MAP[clean]) return SPRITE_ID_MAP[clean];

    const special = {
      urshifurapidstrike: "urshifu-rapidstrike",
      calyrexshadow: "calyrex-shadow",
      calyrexice: "calyrex-ice",
      ursalunabloodmoon: "ursaluna-bloodmoon",
      indeedeef: "indeedee-f",
      ogerponwellspring: "ogerpon-wellspring",
      ogerponhearthflame: "ogerpon-hearthflame",
      ogerponcornerstone: "ogerpon-cornerstone",
      zaciancrowned: "zacian-crowned",
      zamazentacrowned: "zamazenta-crowned",
      tornadustherian: "tornadus-therian",
      landorustherian: "landorus-therian",
      thundurustherian: "thundurus-therian",
      enamorustherian: "enamorus-therian",
      terapagosterastal: "terapagos-terastal",
      terapagosstellar: "terapagos-stellar",
      basculegionf: "basculegion-f",
      meowsticf: "meowstic-f",
      oinkolognef: "oinkologne-f",
      tatsugiridroopy: "tatsugiri-droopy",
      tatsugiristretchy: "tatsugiri-stretchy",
    };
    return special[clean] || clean;
  }

  function handleSpriteError(imgEl) {
    const step = Number(imgEl.dataset.fbStep || "0");
    const sid = imgEl.dataset.sid || "";
    if (!sid) {
      imgEl.style.display = "none";
      if (imgEl.nextElementSibling) imgEl.nextElementSibling.style.display = "flex";
      return;
    }
    if (step === 0) {
      imgEl.dataset.fbStep = "1";
      imgEl.src = `/api/sprites/pokemon/${encodeURIComponent(sid)}.png`;
    } else if (step === 1) {
      imgEl.dataset.fbStep = "2";
      imgEl.src = `https://play.pokemonshowdown.com/sprites/home/${encodeURIComponent(sid)}.png`;
    } else if (step === 2) {
      imgEl.dataset.fbStep = "3";
      imgEl.src = `https://play.pokemonshowdown.com/sprites/gen5/${encodeURIComponent(sid)}.png`;
    } else if (step === 3 && sid.includes("-")) {
      // Last-resort base species sprite for brand-new Legends Z-A / Champions Megas not yet on CDN
      imgEl.dataset.fbStep = "4";
      const baseSid = sid.split("-")[0];
      imgEl.src = `https://play.pokemonshowdown.com/sprites/dex/${encodeURIComponent(baseSid)}.png`;
    } else {
      imgEl.onerror = null;
      imgEl.style.display = "none";
      if (imgEl.nextElementSibling) imgEl.nextElementSibling.style.display = "flex";
    }
  }

  function renderTypeBadge(typeEn, typeZh, lang) {
    if (!typeEn && !typeZh) return "";
    const key = normId(typeEn || typeZh);
    const pal = TYPE_COLORS[key] || TYPE_COLORS.normal;
    const lbl = lang === "en" ? (typeEn || typeZh) : (typeZh || typeEn || "");
    return `<span class="type-pill" style="background:${pal[1]};border-color:${pal[0]};">${escapeAttr(lbl)}</span>`;
  }

  function renderSpriteHtml(speciesName, opts = {}) {
    const size = opts.size || 64;
    const flip = Boolean(opts.flip);
    const fainted = Boolean(opts.fainted);
    const spriteId = opts.spriteId || resolveSpriteId(speciesName);
    const safeName = escapeAttr(speciesName || "?");
    if (!spriteId) {
      return `<div class="sd-sprite-wrap" style="width:${size}px;height:${size}px;"><div class="sd-sprite-empty" style="font-size:${Math.max(10, Math.round(size * 0.28))}px;">?</div></div>`;
    }

    const url = `https://play.pokemonshowdown.com/sprites/dex/${encodeURIComponent(spriteId)}.png`;
    const flipCss = flip ? "transform:scaleX(-1);" : "";
    const faintCss = fainted ? "filter:grayscale(1) opacity(0.42);" : "";
    const teraRing = opts.isTera
      ? `box-shadow:0 0 0 2px ${(TYPE_COLORS[normId(opts.teraType || "stellar")] || TYPE_COLORS.stellar)[0]};`
      : "";
    const initials = escapeAttr(String(speciesName || "?").slice(0, 2).toUpperCase());

    return `
      <div class="sd-sprite-wrap" style="width:${size}px;height:${size}px;position:relative;${teraRing}">
        <img src="${url}" alt="${safeName}" width="${size}" height="${size}" loading="lazy"
             data-sid="${escapeAttr(spriteId)}" data-fb-step="0"
             style="width:${size}px;height:${size}px;object-fit:contain;${flipCss}${faintCss}"
             onerror="window.VGCShowdownDex && window.VGCShowdownDex.handleSpriteError(this);" />
        <div class="sd-sprite-empty" style="display:none;width:${size}px;height:${size}px;font-size:${Math.max(10, Math.round(size * 0.25))}px;">${initials}</div>
      </div>
    `;
  }

  window.VGCShowdownDex = {
    setSpriteMap,
    resolveSpriteId,
    renderTypeBadge,
    renderSpriteHtml,
    handleSpriteError,
    TYPE_COLORS,
  };
})();
