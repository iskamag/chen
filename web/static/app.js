'use strict';
const $ = id => document.getElementById(id);
// Warm sculpted Staunton silhouettes with crisp ivory & lacquered walnut contrast.
const pieceShapes = {
  p: '<circle cx="32" cy="17" r="8"/><path d="M25 27h14l-3 7 3 13H25l3-13z"/>',
  n: '<path d="M21 47c0-9 6-13 11-19l-10 5-8-5 10-14 1-7 8 5c14 3 18 18 16 35z"/><path d="M24 20h3"/>',
  b: '<path d="M32 8c-3 5-11 10-11 17 0 5 4 8 8 9l-6 13h18l-6-13c4-1 8-4 8-9 0-7-8-12-11-17z"/><path d="m35 19-6 8"/>',
  r: '<path d="M18 10h7v7h5v-7h5v7h5v-7h7v14l-7 5 1 18H23l1-18-6-5z"/>',
  q: '<path d="m17 19 6 25h18l6-25-10 12-5-17-5 17z"/><circle cx="16" cy="16" r="3"/><circle cx="32" cy="11" r="3"/><circle cx="48" cy="16" r="3"/>',
  k: '<path d="M32 6v13m-6-7h12"/><path d="M25 44 20 29c-4-11 7-13 12-5 5-8 16-6 12 5l-5 15z"/>'
};
const MODES = {
  hybrid: {
    badge: 'Classic',
    greet: "Tea's warm. Your move.",
    think: 'Thinking…',
    idle: 'Your turn.',
    pounce: 'Pounce! Mine now.',
    check: 'Check!',
    win: 'Nya—checkmate.',
    loss: 'Mrrp… you got me. Rematch?',
    draw: 'A quiet draw.',
    desc: 'Classic (Hybrid): checks forcing tactical replies, then runs tapered PVS within your time budget.'
  },
  serious: {
    badge: 'Scholar',
    greet: 'Glasses on. Shall we?',
    think: 'Calculating…',
    idle: 'Your turn.',
    pounce: 'Ah—unguarded. Thank you.',
    check: 'Check. Watch your king.',
    win: 'Checkmate. Clean game.',
    loss: 'Well played. Rematch?',
    draw: 'Balanced to the end.',
    desc: 'Scholar (Serious): tapered evaluation with principal variation search, transposition table, and quiescence.'
  },
  rainbow: {
    badge: 'Prism',
    greet: 'Watch how the light bends across the board.',
    think: 'Tracing sunbeams…',
    idle: 'The prism settles. Your move.',
    pounce: 'Caught in the glare!',
    check: 'Check—straight down the flare.',
    win: 'Every ray converged on your king.',
    loss: 'Slipped past the prism—rematch?',
    draw: 'Light and shadow in balance.',
    desc: 'Prism (Rainbow): zero PSTs, zero named heuristics, zero floats — pure-integer Sun Lens-Flare, Sword Fresnel BRDF, 4×4 Mirror-PU Radiance Cascade, and promotion bit-waves.'
  }
};
const ALLOWED_MODES = new Set(['rainbow', 'hybrid', 'serious']);
const modeInfo = m => MODES[m] || MODES.rainbow;

function pieceIcon(piece) {
  const white = piece === piece.toUpperCase();
  const image = document.createElement('img');
  image.className = 'piece ' + (white ? 'white' : 'black');
  image.alt = '';
  image.setAttribute('aria-hidden', 'true');
  image.draggable = false;
  const fill = white ? '#fdf4e1' : '#261e1a';
  const stroke = white ? '#3d2f24' : '#e6d8bd';
  const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" style="color-scheme:only light"><g fill="' + fill + '" stroke="' + stroke + '" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">' + pieceShapes[piece.toLowerCase()] + '<path d="M22 47h20l4 7H18z"/><path d="M17 54h30v4H17z"/></g></svg>';
  image.src = 'data:image/svg+xml,' + encodeURIComponent(svg);
  return image;
}

const names = {p:'pawn', n:'knight', b:'bishop', r:'rook', q:'queen', k:'king'};
let state, selected = null, flipped = false, busy = false, activeJob = null, generation = 0;
const squareName = n => 'abcdefgh'[n % 8] + (Math.floor(n / 8) + 1);

function currentMode() {
  const b = $('backend')?.value || state?.backend || 'rainbow';
  return ALLOWED_MODES.has(b) ? b : 'rainbow';
}

function setBusy(value) {
  busy = value;
  if (document.body?.classList) document.body.classList.toggle('busy', value);
  if (document.querySelectorAll) {
    document.querySelectorAll('#setup button,#setup input').forEach(el => { el.disabled = value; });
  }
  const c = $('cancel');
  if (c) c.hidden = !value;
  if (value) mood('thinking', modeInfo(currentMode()).think);
}

async function request(path, data) {
  const endpoint = path.startsWith('/') ? '.' + path : path;
  const response = await fetch(endpoint, data === undefined ? {} : {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(data)
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Request failed');
  return result;
}

function mood(name, line) {
  const stage = $('scene-stage');
  if (stage && stage.dataset) stage.dataset.mood = name;
  const says = $('chen-says');
  if (says) says.textContent = line;
}

function limits() {
  return {
    backend: currentMode(),
    side: $('side').value,
    level: Number($('level').value),
    time_ms: Number($('time').value),
    book: $('book').checked,
    depth: $('depth').value ? Number($('depth').value) : null,
    nodes: $('nodes').value ? Number($('nodes').value) : null
  };
}

async function submit(path, data) {
  const ticket = ++generation;
  try {
    const job = await request(path, data);
    if (ticket !== generation) {
      await request('/api/cancel', {id: job.id});
      return null;
    }
    activeJob = job.id;
    const started = performance.now();
    while (ticket === generation) {
      const status = await request('/api/jobs/' + job.id);
      if (ticket !== generation) return null;
      if (status.phase === 'done') {
        activeJob = null;
        status.state.queue_ms = status.queue_ms;
        return status.state;
      }
      if (status.phase === 'cancelled') throw new Error('Search cancelled.');
      if (status.phase === 'error') throw new Error(status.error);
      if (status.phase === 'queued') {
        mood('thinking', `In queue · ${(Number(status.waiting_ms || 0) / 1000).toFixed(1)}s`);
      } else {
        mood('thinking', modeInfo(currentMode()).think);
      }
      if (performance.now() - started > 65000) {
        await request('/api/cancel', {id: job.id});
        throw new Error('Search timed out.');
      }
      await new Promise(resolve => setTimeout(resolve, 150));
    }
    return null;
  } catch (error) {
    if (ticket !== generation) return null;
    throw error;
  }
}

function react(before, after) {
  const info = modeInfo(after?.backend || currentMode());
  const white = after.human === 'white';
  const count = s => s.pieces.filter(p => p && (p === p.toUpperCase()) === white).length;
  if (after.outcome) {
    const m = after.outcome.includes('Chen wins') ? 'win' : after.outcome.includes('You win') ? 'loss' : 'idle';
    const line = m === 'win' ? info.win : m === 'loss' ? info.loss : info.draw;
    mood(m, line);
  } else if (after.check) {
    mood('check', info.check);
  } else if (before && count(after) < count(before)) {
    mood('pounce', info.pounce);
  } else {
    mood('idle', before ? info.idle : info.greet);
  }
}

function save() {
  try { sessionStorage.setItem('chen-game', JSON.stringify(state)); } catch {}
}

function applyCostumeVisuals(mode) {
  const clean = ALLOWED_MODES.has(mode) ? mode : 'rainbow';
  if (document.body?.dataset) document.body.dataset.mode = clean;
  if (document.querySelectorAll) {
    document.querySelectorAll('.ma-tile').forEach(btn => {
      const on = btn.dataset.modePick === clean;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-checked', String(on));
    });
  }
  const pending = $('mode-pending');
  if (pending) {
    pending.hidden = !(state && state.moves.length > 0 && state.backend !== clean);
  }
}

function syncPills() {
  if (!document.querySelectorAll) return;
  const sideVal = $('side').value;
  document.querySelectorAll('[data-side-pick]').forEach(btn => {
    const on = btn.dataset.sidePick === sideVal;
    btn.classList.toggle('active', on);
    btn.setAttribute('aria-checked', String(on));
  });
  const timeVal = String($('time').value);
  document.querySelectorAll('[data-time-pick]').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.timePick === timeVal);
  });
}

function render() {
  if (!state) return;
  const focused = document.activeElement?.dataset.square;
  $('board').replaceChildren();
  const last = state.moves.at(-1);
  for (let row = 0; row < 8; row++) for (let column = 0; column < 8; column++) {
    const rank = flipped ? row : 7 - row, file = flipped ? 7 - column : column, n = rank * 8 + file;
    const name = squareName(n), piece = state.pieces[n];
    const button = document.createElement('button');
    button.className = 'square';
    button.dataset.square = name;
    if ((rank + file) % 2 === 0) button.classList.add('dark');
    if (selected === name) button.classList.add('selected');
    if (selected && state.legal.some(m => m.startsWith(selected + name))) button.classList.add('target');
    if (last && [last.slice(0, 2), last.slice(2, 4)].includes(name)) button.classList.add('last');
    button.setAttribute('aria-label', name + (piece ? ', ' + (piece === piece.toUpperCase() ? 'white ' : 'black ') + names[piece.toLowerCase()] : ', empty'));
    if (piece) button.append(pieceIcon(piece));
    if (column === 0) {
      const span = document.createElement('span');
      span.className = 'coordinate rank';
      span.textContent = rank + 1;
      button.append(span);
    }
    if (row === 7) {
      const span = document.createElement('span');
      span.className = 'coordinate file';
      span.textContent = 'abcdefgh'[file];
      button.append(span);
    }
    button.onclick = () => click(name);
    $('board').append(button);
  }
  if (focused) document.querySelector(`[data-square="${focused}"]`)?.focus({preventScroll: true});
  const activeMode = ALLOWED_MODES.has(state.backend) ? state.backend : 'rainbow';
  const info = modeInfo(activeMode);
  // Only show status in the footer when it adds real information (outcome, check, or error) — no duplicate "Your move" noise.
  $('status').textContent = state.outcome || (state.check ? 'Check!' : '');

  $('moves').replaceChildren();
  if (!state.moves.length) {
    const empty = document.createElement('span');
    empty.className = 'move-empty';
    empty.textContent = '—';
    $('moves').append(empty);
  } else {
    for (let i = 0; i < state.moves.length; i += 2) {
      const row = document.createElement('div');
      row.className = 'move-row';
      for (const text of [i / 2 + 1 + '.', state.san_moves?.[i] || state.moves[i], state.san_moves?.[i + 1] || state.moves[i + 1] || '']) {
        const span = document.createElement('span');
        span.textContent = text;
        row.append(span);
      }
      $('moves').append(row);
    }
  }
  $('moves').scrollTop = $('moves').scrollHeight;

  const t = state.telemetry;
  const horizon = t?.book ? (t.opening ? `Book: ${t.opening}` : 'Book') : `Depth ${t?.depth}`;
  $('telemetry').textContent = t
    ? `${horizon} · ${t.nodes.toLocaleString()} nodes · ${Math.round(t.nps / 1000)}k nps · ${t.ms}ms (${Math.round(state.queue_ms || 0)}ms q)`
    : 'No search yet.';
  if (t?.rainbow) {
    const sp = t.rainbow.spectrum;
    $('telemetry').textContent += ` · V/B/C ${sp.king_violet}/${sp.king_blue}/${sp.king_cyan} · ${t.rainbow.resonance_ext} X-ray`;
  }
  $('search-description').textContent = info.desc;
  $('revision').textContent = `Build ${state.revision} · ${info.badge} · Lv ${state.level}`;
  applyCostumeVisuals($('backend').value || activeMode);
}

async function promotion(moves) {
  $('promotion-choices').replaceChildren();
  for (const move of moves) {
    const button = document.createElement('button');
    button.value = move;
    button.append(pieceIcon(state.human === 'white' ? move[4].toUpperCase() : move[4]));
    button.setAttribute('aria-label', 'Promote to ' + names[move[4]]);
    $('promotion-choices').append(button);
  }
  $('promotion').returnValue = 'cancel';
  $('promotion').showModal();
  return new Promise(resolve => $('promotion').addEventListener('close', () => resolve($('promotion').returnValue), {once: true}));
}

async function click(name) {
  if (busy || !state || state.outcome || state.side !== state.human) return;
  const moves = selected ? state.legal.filter(m => m.startsWith(selected + name)) : [];
  if (moves.length) {
    const move = moves.length > 1 ? await promotion(moves) : moves[0];
    if (move === 'cancel') return;
    selected = null;
    setBusy(true);
    const before = state;
    try {
      const next = await submit('/api/move', {
        backend: ALLOWED_MODES.has(state.backend) ? state.backend : 'rainbow',
        book: !!state.book,
        side: state.human,
        level: state.level,
        time_ms: state.milliseconds,
        depth: state.depth_limit,
        nodes: state.node_limit,
        moves: state.moves,
        move,
        fen: state.fen
      });
      if (!next) return;
      state = next;
      save();
      react(before, state);
    } catch (error) {
      $('status').textContent = error.message;
      setBusy(false);
      mood('idle', 'Board is unchanged.');
      return;
    }
    setBusy(false);
    render();
    return;
  }
  selected = selected === name ? null : (state.legal.some(m => m.startsWith(name)) ? name : null);
  render();
}

$('setup').onsubmit=async event => {
  event.preventDefault();
  if (busy) return;
  setBusy(true);
  selected = null;
  try {
    const next = await submit('/api/new', limits());
    if (!next) return;
    state = next;
    flipped = state.human === 'black';
    save();
    setBusy(false);
    react(null, state);
    render();
  } catch (error) {
    setBusy(false);
    $('status').textContent = error.message;
    mood('idle', 'Try again in a moment.');
  }
};

document.querySelectorAll('.ma-tile').forEach(btn => {
  btn.onclick = () => {
    if (busy) return;
    const picked = btn.dataset.modePick;
    if (!ALLOWED_MODES.has(picked)) return;
    $('backend').value = picked;
    if (state && state.moves.length === 0) {
      state.backend = picked;
      save();
      render();
    }
    applyCostumeVisuals(picked);
    mood('idle', modeInfo(picked).greet);
  };
});

document.querySelectorAll('[data-side-pick]').forEach(btn => {
  btn.onclick = () => {
    if (busy) return;
    $('side').value = btn.dataset.sidePick;
    syncPills();
  };
});

document.querySelectorAll('[data-time-pick]').forEach(btn => {
  btn.onclick = () => {
    if (busy) return;
    $('time').value = btn.dataset.timePick;
    if (state && state.moves.length === 0) {
      state.milliseconds = Number($('time').value);
      save();
    }
    syncPills();
  };
});

$('level').oninput = () => {
  $('level-value').textContent = $('level').value;
  if (state && state.moves.length === 0) {
    state.level = Number($('level').value);
    save();
  }
};
$('book').onchange = () => {
  if (state && state.moves.length === 0) {
    state.book = $('book').checked;
    save();
  }
};
$('flip').onclick = () => { flipped = !flipped; render(); };
$('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText(state.fen);
    $('copy').textContent = 'Copied ✓';
    setTimeout(() => { $('copy').textContent = 'FEN'; }, 1600);
  } catch {
    $('status').textContent = state.fen;
  }
};
$('cancel').onclick = async () => {
  generation++;
  const id = activeJob;
  activeJob = null;
  setBusy(false);
  $('status').textContent = 'Search cancelled.';
  mood('idle', 'Paused.');
  if (id) try { await request('/api/cancel', {id}); } catch {}
};

fetch('./chen-scene.svg')
  .then(response => response.text())
  .then(svg => { $('scene-art').innerHTML = svg; });

(async () => {
  try {
    let saved;
    try { saved = JSON.parse(sessionStorage.getItem('chen-game')); } catch {}
    const restored = !!(saved && Array.isArray(saved.moves) && saved.moves.length > 0 && saved.pieces?.length === 64);
    state = restored ? saved : await request('/api/state');
    const hashMode = (location.hash || '').replace(/^#/, '');
    if (!restored && ALLOWED_MODES.has(hashMode)) state.backend = hashMode;
    if (!ALLOWED_MODES.has(state.backend)) state.backend = 'rainbow';
    if (!restored) state.book = $('book').checked;
    if (![100, 500, 1000].includes(state.milliseconds)) state.milliseconds = 1000;
    if (state.san_moves?.length !== state.moves.length) {
      const replay = await request('/api/state', {moves: state.moves, side: state.human, level: state.level});
      state.san_moves = replay.san_moves;
    }
    save();
    $('backend').value = state.backend;
    $('book').checked = state.book !== false;
    flipped = state.human === 'black';
    $('side').value = state.human;
    $('level').value = state.level;
    $('level-value').textContent = state.level;
    $('time').value = state.milliseconds;
    $('depth').value = state.depth_limit === 64 ? '' : state.depth_limit || '';
    $('nodes').value = state.node_limit || '';
    syncPills();
    applyCostumeVisuals(state.backend);
    mood('idle', modeInfo(state.backend).greet);
    render();
  } catch (error) {
    $('status').textContent = 'Could not connect: ' + error.message;
  }
})();
