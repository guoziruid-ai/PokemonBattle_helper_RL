#!/usr/bin/env node
'use strict';

/**
 * Direct Local Pokemon Showdown Battle Worker with:
 *  1. 100% Authentic compiled Showdown Battle engine (Gen 9 VGC + Pokémon Champions + Doubles)
 *  2. Exact Ground-Truth PRNG Roll Instrumentation (16-roll 85%-100% damage tier, accuracy roll/100,
 *     crit roll, secondary effect/flinch/status rolls, consecutive Protect 1/3^k, status immobilize,
 *     and speed-tie coin flips) WITHOUT modifying external/pokemon-showdown source files.
 *  3. O(1) Instantaneous Turn Rollback via Battle.toJSON() / Battle.fromJSON().
 *
 * Protocol: newline-delimited JSON commands on stdin -> newline-delimited JSON responses on stdout.
 * Must be launched with cwd = <project>/external/pokemon-showdown.
 */

const path = require('path');
const readline = require('readline');
const SD_ROOT = process.cwd();
const { Battle, extractChannelMessages } = require(path.join(SD_ROOT, 'dist', 'sim', 'battle.js'));
const { Teams } = require(path.join(SD_ROOT, 'dist', 'sim', 'teams.js'));
const { PRNG } = require(path.join(SD_ROOT, 'dist', 'sim', 'prng.js'));

let battle = null;
let p1Lines = [];
let p2Lines = [];
let omniLines = [];
let p1Request = null;
let p2Request = null;
let currentTurnRng = [];
let pendingSendLines = [];
let battleEnded = false;
let winnerName = '';

// Checkpoints keyed by string id -> complete battle + stream state
const checkpoints = new Map();

function resetBuffers() {
  p1Lines = [];
  p2Lines = [];
  omniLines = [];
  p1Request = null;
  p2Request = null;
  currentTurnRng = [];
  pendingSendLines = [];
  battleEnded = false;
  winnerName = '';
}

function handleBattleSend(type, data) {
  const text = Array.isArray(data) ? data.join('\n') : String(data || '');
  if (type === 'sideupdate') {
    const nl = text.indexOf('\n');
    if (nl < 0) return;
    const slot = text.slice(0, nl).trim();
    const rest = text.slice(nl + 1);
    for (const line of rest.split('\n')) {
      if (!line) continue;
      if (line.startsWith('|request|')) {
        const rawJson = line.slice('|request|'.length).trim();
        if (rawJson) {
          try {
            const parsed = JSON.parse(rawJson);
            if (slot === 'p1') p1Request = parsed;
            else if (slot === 'p2') p2Request = parsed;
          } catch (_e) {}
        }
      } else {
        if (slot === 'p1') p1Lines.push(line);
        else if (slot === 'p2') p2Lines.push(line);
      }
    }
    return;
  }

  if (type === 'update') {
    const channels = extractChannelMessages(text, [-1, 1, 2]);
    for (const ln of (channels[1] || [])) {
      if (ln) p1Lines.push(ln);
    }
    for (const ln of (channels[2] || [])) {
      if (ln) p2Lines.push(ln);
    }
    for (const ln of (channels[-1] || [])) {
      if (ln) omniLines.push(ln);
      if (ln && ln.startsWith('|win|')) {
        battleEnded = true;
        winnerName = ln.slice('|win|'.length).trim();
      } else if (ln && ln === '|tie') {
        battleEnded = true;
        winnerName = '';
      }
    }
    return;
  }

  if (type === 'end') {
    battleEnded = true;
    try {
      const endObj = JSON.parse(text);
      if (endObj && endObj.winner) winnerName = String(endObj.winner);
    } catch (_e) {}
  }
}

function formatMonRef(mon) {
  if (!mon) return { side: '', species: '', hp: 0, maxhp: 0 };
  return {
    side: mon.side ? mon.side.id : '',
    species: mon.species ? mon.species.name : (mon.name || ''),
    hp: Number(mon.hp || 0),
    maxhp: Number(mon.maxhp || 0),
  };
}

function describeSecondary(sec) {
  if (!sec) return 'effect';
  if (sec.volatileStatus === 'flinch') return 'flinch';
  if (sec.status) return `status:${sec.status}`;
  if (sec.boosts) {
    return Object.entries(sec.boosts)
      .map(([k, v]) => `boost:${k}:${v}`)
      .join(',');
  }
  if (sec.self && sec.self.boosts) {
    return Object.entries(sec.self.boosts)
      .map(([k, v]) => `selfboost:${k}:${v}`)
      .join(',');
  }
  if (sec.volatileStatus) return `volatile:${sec.volatileStatus}`;
  return 'secondary';
}

function instrumentBattle(b) {
  if (!b || b._vgcInstrumentedLive) return;
  Object.defineProperty(b, '_vgcInstrumentedLive', {
    value: true,
    enumerable: false,
    writable: true,
    configurable: true,
  });

  const ctxStack = [];
  const currentCtx = () => (ctxStack.length ? ctxStack[ctxStack.length - 1] : null);

  // 1. Wrap randomChance to observe exact rolled value (0..den-1) without altering PRNG consumption
  const origRandomChance = b.randomChance.bind(b);
  b.randomChance = function (numerator, denominator) {
    if (this.forceRandomChance !== null) return this.forceRandomChance;
    const roll = this.prng.random(denominator);
    const passed = roll < numerator;
    const ctx = currentCtx();
    const evId = this.event && this.event.id ? String(this.event.id) : '';
    const effId = this.effect && this.effect.id ? String(this.effect.id) : '';

    if (ctx && ctx.phase === 'accuracy' && !ctx.suppress) {
      const tgt = this.activeTarget || (ctx.targets && ctx.targets[0]) || null;
      if (numerator < denominator) {
        currentTurnRng.push({
          kind: 'accuracy',
          turn: this.turn,
          actor: formatMonRef(ctx.actor),
          target: formatMonRef(tgt),
          move: ctx.move ? (ctx.move.name || ctx.move.id) : '',
          move_id: ctx.move ? ctx.move.id : '',
          num: numerator,
          den: denominator,
          roll,
          passed,
        });
      }
    } else if (ctx && ctx.phase === 'damage' && !ctx.suppress) {
      // Critical hit roll inside getDamage (1 / critMult)
      currentTurnRng.push({
        kind: 'crit',
        turn: this.turn,
        actor: formatMonRef(ctx.actor),
        target: formatMonRef(ctx.target),
        move: ctx.move ? (ctx.move.name || ctx.move.id) : '',
        move_id: ctx.move ? ctx.move.id : '',
        num: numerator,
        den: denominator,
        roll,
        passed,
      });
    } else if (evId === 'StallMove' || effId === 'stall') {
      const actor = this.activePokemon || (this.event && this.event.target) || null;
      currentTurnRng.push({
        kind: 'protect',
        turn: this.turn,
        actor: formatMonRef(actor),
        move: this.activeMove ? (this.activeMove.name || this.activeMove.id) : 'Protect',
        move_id: this.activeMove ? this.activeMove.id : 'protect',
        num: numerator,
        den: denominator,
        roll,
        passed,
      });
    } else if (evId === 'BeforeMove' && (effId === 'par' || effId === 'frz' || effId === 'confusion')) {
      const actor = (this.event && this.event.target) || this.activePokemon || null;
      currentTurnRng.push({
        kind: 'status_check',
        turn: this.turn,
        status: effId,
        actor: formatMonRef(actor),
        num: numerator,
        den: denominator,
        roll,
        passed,
      });
    } else if (effId === 'healer' || effId === 'shedskin' || effId === 'effectspore' || effId === 'flamebody' || effId === 'static' || effId === 'poisonpoint') {
      const actor = (this.event && this.event.target) || this.activePokemon || null;
      currentTurnRng.push({
        kind: 'ability_rng',
        turn: this.turn,
        ability: this.effect ? (this.effect.name || effId) : effId,
        actor: formatMonRef(actor),
        num: numerator,
        den: denominator,
        roll,
        passed,
      });
    }
    return passed;
  };

  // 2. Wrap randomizer(baseDamage) to capture EXACT 16-roll damage slot (85%..100%)
  b.randomizer = function (baseDamage) {
    const tr = this.trunc;
    const r = this.random(16); // 0..15; 0 => 100% max roll, 15 => 85% min roll
    const rollPct = 100 - r;
    const rollSlot = 16 - r; // 1 = 85% min, 16 = 100% max
    const outDmg = tr(tr(baseDamage * rollPct) / 100);
    const ctx = currentCtx();
    if (ctx && ctx.phase === 'damage' && !ctx.suppress) {
      ctx.lastRoll = {
        roll_pct: rollPct,
        roll_slot: rollSlot,
        roll_total: 16,
        pre_base: baseDamage,
        post_rand: outDmg,
      };
    }
    return outDmg;
  };

  // 3. Wrap hitStepAccuracy
  const origHitStepAcc = b.actions.hitStepAccuracy.bind(b.actions);
  b.actions.hitStepAccuracy = function (targets, pokemon, move) {
    ctxStack.push({ phase: 'accuracy', actor: pokemon, targets, move, suppress: false });
    try {
      return origHitStepAcc(targets, pokemon, move);
    } finally {
      ctxStack.pop();
    }
  };

  // 4. Wrap getDamage + modifyDamage to attach exact final HP damage & effectiveness to the 16-roll record
  const origGetDamage = b.actions.getDamage.bind(b.actions);
  b.actions.getDamage = function (source, target, move, suppressMessages) {
    const mvObj = typeof move === 'string' ? b.dex.getActiveMove(move) : move;
    const ctx = {
      phase: 'damage',
      actor: source,
      target,
      move: mvObj,
      suppress: Boolean(suppressMessages),
      lastRoll: null,
    };
    ctxStack.push(ctx);
    try {
      const finalDmg = origGetDamage(source, target, move, suppressMessages);
      if (!suppressMessages && ctx.lastRoll && typeof finalDmg === 'number' && finalDmg > 0) {
        const moveHit = target && mvObj && typeof mvObj === 'object' ? target.getMoveHitData(mvObj) : null;
        const isCrit = Boolean(moveHit && moveHit.crit);
        const typeMod = moveHit && typeof moveHit.typeMod === 'number' ? moveHit.typeMod : 0;
        const effMult = typeMod > 0 ? Math.pow(2, typeMod) : (typeMod < 0 ? Math.pow(0.5, -typeMod) : 1);
        const rPct = ctx.lastRoll.roll_pct;
        const maxHp = Math.max(1, Number((target && target.maxhp) || 100));
        const minFinal = Math.max(1, Math.floor(finalDmg * 85 / rPct));
        const maxFinal = Math.max(finalDmg, Math.ceil(finalDmg * 100 / rPct));
        currentTurnRng.push({
          kind: 'damage_roll',
          turn: b.turn,
          actor: formatMonRef(source),
          target: formatMonRef(target),
          move: mvObj && typeof mvObj === 'object' ? (mvObj.name || mvObj.id) : String(move),
          move_id: mvObj && typeof mvObj === 'object' ? mvObj.id : String(move),
          roll_pct: rPct,
          roll_slot: ctx.lastRoll.roll_slot,
          roll_total: 16,
          damage_hp: finalDmg,
          min_hp: minFinal,
          max_hp: maxFinal,
          target_max_hp: maxHp,
          damage_pct: Number(((finalDmg / maxHp) * 100).toFixed(1)),
          min_pct: Number(((minFinal / maxHp) * 100).toFixed(1)),
          max_pct: Number(((maxFinal / maxHp) * 100).toFixed(1)),
          is_crit: isCrit,
          effectiveness: effMult,
          ko: target ? finalDmg >= Number(target.hp || 0) : false,
        });
      }
      return finalDmg;
    } finally {
      ctxStack.pop();
    }
  };

  // 5. Wrap secondaries to log exact secondary effect / flinch / status / stat-drop rolls
  const origSecondaries = b.actions.secondaries.bind(b.actions);
  const origRandom = b.random.bind(b);
  let activeSecCtx = null;

  b.random = function (m, n) {
    const val = origRandom(m, n);
    if (activeSecCtx && m === 100 && n === undefined) {
      activeSecCtx.lastRandom100 = val;
    }
    return val;
  };

  b.actions.secondaries = function (targets, source, move, moveData, isSelf) {
    if (!moveData || !moveData.secondaries) return origSecondaries(targets, source, move, moveData, isSelf);
    // Capture each secondary roll accurately by inspecting the secondaries array per target
    for (const target of targets) {
      if (target === false) continue;
      const secs = b.runEvent('ModifySecondaries', target, source, moveData, moveData.secondaries.slice());
      for (const secondary of secs) {
        const chance = typeof secondary.chance === 'number' ? secondary.chance : 100;
        const secondaryRoll = origRandom(100);
        const secondaryOverflow = (secondary.boosts || secondary.self) && b.gen <= 8;
        const passed = (typeof secondary.chance === 'undefined' || secondaryRoll < chance || (secondaryOverflow && chance >= 100));
        if (chance > 0 && chance < 100) {
          currentTurnRng.push({
            kind: 'secondary',
            turn: b.turn,
            actor: formatMonRef(source),
            target: formatMonRef(target),
            move: move ? (move.name || move.id) : '',
            move_id: move ? move.id : '',
            chance,
            roll: secondaryRoll,
            passed: Boolean(passed),
            effect: describeSecondary(secondary),
          });
        }
        if (passed) {
          b.actions.moveHit(target, source, move, secondary, true, isSelf);
        }
      }
    }
  };

  // 6. Wrap speedSort to detect exact 50/50 Speed Ties between active move actions
  const origSpeedSort = b.speedSort.bind(b);
  b.speedSort = function (list, comparator) {
    const cmp = comparator || b.comparePriority;
    const tiedGroups = [];
    if (Array.isArray(list) && list.length >= 2) {
      const moveItems = list.filter(x => x && x.choice === 'move' && x.pokemon && x.pokemon.isActive);
      for (let i = 0; i < moveItems.length; i++) {
        for (let j = i + 1; j < moveItems.length; j++) {
          if (cmp(moveItems[i], moveItems[j]) === 0) {
            tiedGroups.push([moveItems[i], moveItems[j]]);
          }
        }
      }
    }
    const res = origSpeedSort(list, comparator);
    for (const [a, c] of tiedGroups) {
      const idxA = list.indexOf(a);
      const idxC = list.indexOf(c);
      if (idxA >= 0 && idxC >= 0) {
        const first = idxA < idxC ? a : c;
        const second = idxA < idxC ? c : a;
        currentTurnRng.push({
          kind: 'speed_tie',
          turn: b.turn,
          winner: formatMonRef(first.pokemon),
          loser: formatMonRef(second.pokemon),
          winner_move: first.move ? (first.move.name || first.move.id) : '',
          loser_move: second.move ? (second.move.name || second.move.id) : '',
          speed: Number(first.speed || 0),
        });
      }
    }
    return res;
  };
}

function getSidePending(side) {
  if (!side || !side.activeRequest || side.activeRequest.wait) return false;
  if (side.isChoiceDone()) return false;
  return true;
}

function makeDeltaResponse(prevP1Len, prevP2Len, extra = {}) {
  return {
    ok: true,
    turn: battle ? battle.turn : 0,
    ended: Boolean(battle && (battle.ended || battleEnded)),
    winner: (battle && battle.winner) || winnerName || '',
    p1_to_move: battle && !battle.ended ? getSidePending(battle.p1) : false,
    p2_to_move: battle && !battle.ended ? getSidePending(battle.p2) : false,
    p1_lines: p1Lines.slice(prevP1Len),
    p2_lines: p2Lines.slice(prevP2Len),
    p1_request: p1Request,
    p2_request: p2Request,
    rng_events: currentTurnRng.slice(),
    ...extra,
  };
}

function handleCommand(msg) {
  const cmd = msg.cmd;
  if (cmd === 'start') {
    resetBuffers();
    checkpoints.clear();
    const formatid = String(msg.format || 'gen9vgc2025regi');
    const p1Packed = msg.p1_packed || Teams.pack(Teams.import(msg.p1_paste || ''));
    const p2Packed = msg.p2_packed || Teams.pack(Teams.import(msg.p2_paste || ''));
    const opts = {
      formatid,
      send: handleBattleSend,
    };
    if (msg.seed) opts.seed = msg.seed;
    battle = new Battle(opts);
    instrumentBattle(battle);
    battle.setPlayer('p1', { name: msg.p1_name || 'Player1', team: p1Packed });
    battle.setPlayer('p2', { name: msg.p2_name || 'Player2', team: p2Packed });
    if (msg.ots_mode && battle.ruleTable && !battle.ruleTable.has('openteamsheets') && !battle.ruleTable.has('forceopenteamsheets')) {
      // Emit synthetic showteam when user toggles OTS on a non-default-OTS format
      p1Lines.push(`|showteam|p2|${p2Packed}`);
      p2Lines.push(`|showteam|p1|${p1Packed}`);
    }
    battle.sendUpdates();
    return makeDeltaResponse(0, 0, {
      p1_full_lines: p1Lines.slice(),
      p2_full_lines: p2Lines.slice(),
      prng_seed: battle.prng ? battle.prng.getSeed() : '',
    });
  }

  if (!battle) {
    return { ok: false, error: 'Battle not started' };
  }

  if (cmd === 'choose') {
    const prevP1Len = p1Lines.length;
    const prevP2Len = p2Lines.length;
    currentTurnRng = [];
    if (msg.p1_choice && getSidePending(battle.p1)) {
      const ok1 = battle.choose('p1', String(msg.p1_choice));
      if (!ok1) {
        return { ok: false, error: `Invalid P1 choice: ${msg.p1_choice} (${battle.p1.choice.error || ''})` };
      }
    }
    if (msg.p2_choice && !battle.ended && getSidePending(battle.p2)) {
      const ok2 = battle.choose('p2', String(msg.p2_choice));
      if (!ok2) {
        // Fallback to default choice if P2 choice conflicted
        battle.choose('p2', 'default');
      }
    }
    battle.sendUpdates();
    return makeDeltaResponse(prevP1Len, prevP2Len);
  }

  if (cmd === 'checkpoint') {
    const cid = String(msg.checkpoint_id);
    checkpoints.set(cid, {
      battle_json: JSON.stringify(battle.toJSON()),
      p1_lines: p1Lines.slice(),
      p2_lines: p2Lines.slice(),
      omni_lines: omniLines.slice(),
      p1_request: p1Request ? JSON.parse(JSON.stringify(p1Request)) : null,
      p2_request: p2Request ? JSON.parse(JSON.stringify(p2Request)) : null,
      ended: Boolean(battle.ended || battleEnded),
      winner: (battle.winner || winnerName || ''),
    });
    return { ok: true, checkpoint_id: cid, count: checkpoints.size };
  }

  if (cmd === 'restore') {
    const cid = String(msg.checkpoint_id);
    const saved = checkpoints.get(cid);
    if (!saved) {
      return { ok: false, error: `Checkpoint '${cid}' not found` };
    }
    const restored = Battle.fromJSON(saved.battle_json);
    restored.restart(handleBattleSend);
    if (msg.reseed_rng !== false) {
      restored.prng = new PRNG();
    }
    battle = restored;
    instrumentBattle(battle);
    p1Lines = saved.p1_lines.slice();
    p2Lines = saved.p2_lines.slice();
    omniLines = saved.omni_lines.slice();
    p1Request = saved.p1_request ? JSON.parse(JSON.stringify(saved.p1_request)) : (battle.p1.activeRequest || null);
    p2Request = saved.p2_request ? JSON.parse(JSON.stringify(saved.p2_request)) : (battle.p2.activeRequest || null);
    battleEnded = saved.ended;
    winnerName = saved.winner;
    currentTurnRng = [];
    return {
      ok: true,
      checkpoint_id: cid,
      turn: battle.turn,
      ended: battleEnded,
      winner: winnerName,
      p1_to_move: !battleEnded ? getSidePending(battle.p1) : false,
      p2_to_move: !battleEnded ? getSidePending(battle.p2) : false,
      p1_full_lines: p1Lines.slice(),
      p2_full_lines: p2Lines.slice(),
      p1_request: p1Request,
      p2_request: p2Request,
      rng_events: [],
      prng_seed: battle.prng ? battle.prng.getSeed() : '',
    };
  }

  if (cmd === 'snapshot') {
    return {
      ok: true,
      turn: battle.turn,
      ended: Boolean(battle.ended || battleEnded),
      winner: (battle.winner || winnerName || ''),
      p1_to_move: !battleEnded ? getSidePending(battle.p1) : false,
      p2_to_move: !battleEnded ? getSidePending(battle.p2) : false,
      p1_full_lines: p1Lines.slice(),
      p2_full_lines: p2Lines.slice(),
      p1_request: p1Request,
      p2_request: p2Request,
      prng_seed: battle.prng ? battle.prng.getSeed() : '',
    };
  }

  if (cmd === 'prune_checkpoints') {
    const keepSet = new Set((msg.keep_ids || []).map(String));
    for (const key of Array.from(checkpoints.keys())) {
      if (!keepSet.has(key)) checkpoints.delete(key);
    }
    return { ok: true, count: checkpoints.size };
  }

  if (cmd === 'quit') {
    return { ok: true, bye: true };
  }

  return { ok: false, error: `Unknown command: ${cmd}` };
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  let resp;
  try {
    const msg = JSON.parse(trimmed);
    resp = handleCommand(msg);
  } catch (err) {
    resp = { ok: false, error: err && err.stack ? String(err.stack) : String(err) };
  }
  process.stdout.write(JSON.stringify(resp) + '\n');
  if (resp && resp.bye) {
    process.exit(0);
  }
});
