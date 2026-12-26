// Draw a building on the sheet: click its corners, then drag its walls or type their lengths.
// Runs once inside the sheet's gr.HTML, which gives it `element` and `trigger`. Python puts the board in the sheet
// (page.board) and gets every finished outline as an "edit" event; src/v2/outline.py checks it again there.
const GRID = 0.5, FINE = 0.1, NEAR = 0.6, SHORTEST = 0.3, MOST = 32;
let board = null, pts = [], closed = false, at = null, drag = null, typing = null;

const flat = (a, b) => Math.abs(a[1] - b[1]) < 1e-6; // runs left-right
const same = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-6;
const snap = (v, step) => Math.round(Math.round(v / step) * step * 100) / 100;
const walls = p => p.map((a, k) => [a, p[(k + 1) % p.length]]);
const metres = v => (Math.abs(v * 10 - Math.round(v * 10)) < 1e-6 ? v.toFixed(1) : v.toFixed(2)) + ' m';

// Straight walls are their own bounding boxes, so two of them meet exactly when their boxes do.
const meet = ([a, b], [c, d]) => [0, 1].every(i => Math.max(Math.min(a[i], b[i]), Math.min(c[i], d[i])) <= Math.min(Math.max(a[i], b[i]), Math.max(c[i], d[i])) + 1e-6);

function crosses(p) {
  const w = walls(p), n = w.length;
  return w.some((a, i) => w.some((b, j) => j > i + 1 && !(i === 0 && j === n - 1) && meet(a, b)));
}

function tidy(p) { // without corners that are none
  for (let k = 0; k < p.length && p.length > 2; k++) {
    const a = p[(k + p.length - 1) % p.length], b = p[k], c = p[(k + 1) % p.length];
    if (same(a, b) || (flat(a, b) && flat(b, c)) || (!flat(a, b) && !flat(b, c))) { p = p.filter((_, i) => i !== k); k = -1; }
  }
  return p;
}

// ------------------------------------------------------------------ what a click or a drag would give; null: not possible
function finished() {
  const last = pts.at(-1), first = pts[0];
  const p = last[0] === first[0] || last[1] === first[1] ? pts : [...pts, flat(pts.at(-2), last) ? [last[0], first[1]] : [first[0], last[1]]];
  const t = tidy(p);
  return t.length > 3 && !crosses(t) ? t : null;
}

function added(p) {
  const to = p.map(v => snap(v, GRID)), last = pts.at(-1), before = pts.at(-2);
  if (!last) return [to];
  const level = Math.abs(to[0] - last[0]) >= Math.abs(to[1] - last[1]) ? 1 : 0;
  to[level] = last[level];
  if (same(to, last)) return null;
  const kept = before && flat(before, last) === flat(last, to) ? pts.slice(0, -1) : pts; // in line with the last wall: that wall gets longer or shorter
  const start = kept.at(-1), others = kept.slice(1).map((c, k) => [kept[k], c]).slice(0, -1);
  return same(to, start) || kept.length >= MOST || others.some(w => meet(w, [start, to])) ? null : [...kept, to];
}

function moved(k, value) { // wall k at another place; the walls beside it get longer or shorter
  const n = pts.length, i = flat(pts[k], pts[(k + 1) % n]) ? 1 : 0, p = pts.map(c => [...c]);
  p[k][i] = p[(k + 1) % n][i] = value;
  for (const [a, b] of [[(k + n - 1) % n, k], [(k + 1) % n, (k + 2) % n]]) {
    const was = pts[b][i] - pts[a][i], is = p[b][i] - p[a][i];
    if (was * is <= 0 || Math.abs(is) < SHORTEST - 1e-6) return null;
  }
  return crosses(p) ? null : p;
}

function resized(k, length) { // wall k with another length: the wall after it moves
  const [a, b] = walls(pts)[k], i = flat(a, b) ? 0 : 1;
  return moved((k + 1) % pts.length, Math.round((a[i] + Math.sign(b[i] - a[i]) * length) * 100) / 100);
}

// ------------------------------------------------------------------------------------------------------------- drawing
function show() {
  const all = pts.length ? pts : [[0, 0]], [x, y] = [0, 1].map(i => all.map(p => p[i]));
  const room = board.getBoundingClientRect(); // a metre is at least 20 pixels, so that a finger finds the grid on a phone
  const [w0, h0] = [Math.min(+board.dataset.wide, room.width / 20), Math.min(+board.dataset.high, room.height / 20)];
  const box = drag ? null : [Math.min(-w0 / 2, Math.min(...x) - 2.5), Math.min(-h0 / 2, Math.min(...y) - 2.5), Math.max(w0 / 2, Math.max(...x) + 2.5), Math.max(h0 / 2, Math.max(...y) + 2.5)];
  if (box) board.setAttribute('viewBox', `${box[0]} ${box[1]} ${box[2] - box[0]} ${box[3] - box[1]}`);
  const text = Math.max(0.5, 13 / board.getScreenCTM().a); // letters of at least 13 pixels
  const line = p => p.map(c => c.join(',')).join(' ');
  const turn = pts.length > 2 ? Math.sign(walls(pts).reduce((s, [a, b]) => s + a[0] * b[1] - b[0] * a[1], 0)) : 1;
  const label = ([a, b], k, off) => {
    const long = Math.hypot(b[0] - a[0], b[1] - a[1]), u = [(b[0] - a[0]) / long, (b[1] - a[1]) / long];
    const c = [(a[0] + b[0]) / 2 + off * turn * u[1], (a[1] + b[1]) / 2 - off * turn * u[0]], t = metres(long), w = text * 0.62 * t.length;
    const typed = closed ? ` class="len" data-wall="${k}" tabindex="0" role="button" aria-label="Wall ${k + 1}, ${t} long. Type another length."` : '';
    return `<g${typed}${flat(a, b) ? '' : ` transform="rotate(-90 ${c[0]} ${c[1]})"`}><rect x="${c[0] - w / 2}" y="${c[1] - text * 0.62}" width="${w}" height="${text * 1.24}" rx=".08"/>`
      + `<text x="${c[0]}" y="${c[1] + text * 0.35}" text-anchor="middle" font-size="${text}">${t}</text></g>`;
  };
  let ink = '';
  if (closed) {
    const [area, round] = walls(pts).reduce(([s, r], [a, b]) => [s + (a[0] * b[1] - b[0] * a[1]) / 2, r + Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1])], [0, 0]);
    const t = +board.dataset.wall, inside = +board.dataset.share * (Math.abs(area) - round * t + 4 * t * t);
    ink = `<polygon class="solid" points="${line(pts)}"/>` + walls(pts).map(([a, b], k) => `<line class="grab ${flat(a, b) ? 'ns' : 'ew'}" data-wall="${k}" x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}"/>`).join('')
      + walls(pts).map((w, k) => label(w, k, 0.12 + text)).join('');
    facts(`${Math.max(0, inside).toFixed(0)} m²`, `${metres(Math.max(...x) - Math.min(...x)).slice(0, -2)} × ${metres(Math.max(...y) - Math.min(...y))}`);
  } else {
    const closing = at && pts.length > 2 && Math.hypot(at[0] - pts[0][0], at[1] - pts[0][1]) < NEAR;
    const then = at && (closing ? finished() && [...finished(), pts[0]] : added(at));
    const tip = then ? then.at(-1) : null;
    if (then && pts.length) ink += `<polyline class="next" points="${line(then)}"/>`;
    if (tip && !closing && pts.length > 1 && (tip[0] === pts[0][0] || tip[1] === pts[0][1])) ink += `<line class="level" x1="${tip[0]}" y1="${tip[1]}" x2="${pts[0][0]}" y2="${pts[0][1]}"/>`;
    if (pts.length) ink += `<polyline class="done" points="${line(pts)}"/>` + pts.map((p, k) => `<circle cx="${p[0]}" cy="${p[1]}" r="${k ? 0.13 : 0.24}"${k ? '' : ' class="first"'}/>`).join('');
    if (tip && !closing) ink += `<circle class="tip-at" cx="${tip[0]}" cy="${tip[1]}" r=".16"/>` + (pts.length ? label([pts.length < then.length ? pts.at(-1) : then.at(-2), tip], -1, 0.1 + text) : '');
    facts('–', '–');
  }
  board.querySelector('.ink').innerHTML = ink;
  board.classList.toggle('closed', closed);
  const say = closed ? 'Drag a wall to move it, or click a length to type it.' : !pts.length ? 'Click the first corner of your building on the grid.'
    : pts.length < 3 ? 'Click the next corner. Walls always run straight.' : 'Click the next corner, or the first one again to finish.';
  if (!typing) tell(say);
  element.querySelectorAll('.tip button').forEach(b => { b.disabled = !pts.length; });
}

function tell(text) {
  const tip = element.querySelector('.tip span');
  if (tip.textContent !== text) tip.textContent = text;
}

function facts(area, sides) {
  const dd = element.querySelectorAll('.titleblock dd');
  if (dd[0].textContent !== area) dd[0].textContent = area;
  if (dd[1].textContent !== sides) dd[1].textContent = sides;
}

// ------------------------------------------------------------------------------------------------------------- actions
const send = () => trigger('edit', {outline: closed ? pts : null});
const unsay = () => element.querySelector('.say')?.remove();

function click(p) {
  unsay();
  if (closed) return;
  if (pts.length > 2 && Math.hypot(p[0] - pts[0][0], p[1] - pts[0][1]) < NEAR) {
    const f = finished();
    if (f) { pts = f; closed = true; at = null; send(); }
  } else pts = added(p) ?? pts;
  show();
}

function undo() {
  unsay();
  if (closed) { closed = false; send(); } else pts = pts.slice(0, -1);
  show();
}

function type(k) { // a box over the length of wall k
  const [a, b] = walls(pts)[k], long = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const g = element.querySelector(`.len[data-wall="${k}"]`).getBoundingClientRect(), sheet = board.parentElement.getBoundingClientRect();
  typing?.remove();
  const input = typing = Object.assign(document.createElement('input'), {className: 'typed', value: metres(long).slice(0, -2), inputMode: 'decimal'});
  input.setAttribute('aria-label', `Length of wall ${k + 1} in metres`);
  input.style.left = `${g.x + g.width / 2 - sheet.x}px`; input.style.top = `${g.y + g.height / 2 - sheet.y}px`;
  const done = keep => {
    if (typing !== input) return;
    const v = parseFloat(input.value.replace(',', '.')), p = keep && v > 0 && Math.abs(v - long) > 0.004 ? resized(k, v) : null;
    if (keep && v > 0 && Math.abs(v - long) > 0.004 && !p) { input.classList.add('no'); tell(`${input.value} m doesn't fit here: walls would cross or get shorter than ${SHORTEST} m.`); return; }
    typing = null; input.remove();
    if (p) { pts = p; send(); }
    show();
    if (keep !== null) element.querySelector(`.len[data-wall="${k}"]`)?.focus();
  };
  input.addEventListener('keydown', e => { e.stopPropagation(); if (e.key === 'Enter') done(true); if (e.key === 'Escape') done(false); });
  input.addEventListener('input', () => input.classList.remove('no'));
  input.addEventListener('blur', () => { done(true); if (typing === input) done(null); });
  board.parentElement.append(input); input.focus(); input.select();
}

const place = e => { const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(board.getScreenCTM().inverse()); return [p.x, p.y]; };
const on = (name, f) => element.addEventListener(name, e => { if (board?.isConnected) f(e); });

on('click', e => {
  if (e.target.closest('[data-undo]')) return undo();
  if (e.target.closest('[data-clear]')) { const was = closed; pts = []; closed = false; at = null; unsay(); if (was) send(); return show(); }
  const len = e.target.closest('.len');
  if (len) return type(+len.dataset.wall);
  if (e.target.closest('svg.board')) click(place(e));
});
on('pointerdown', e => {
  const wall = e.target.closest('.grab');
  if (!wall) return;
  unsay(); drag = {k: +wall.dataset.wall, from: pts}; board.setPointerCapture(e.pointerId); e.preventDefault();
});
on('pointermove', e => {
  if (drag) pts = moved(drag.k, snap(place(e)[flat(...walls(pts)[drag.k]) ? 1 : 0], FINE)) ?? pts;
  else if (closed || !e.target.closest('svg.board')) return;
  else at = place(e);
  show();
});
for (const name of ['pointerup', 'pointercancel']) on(name, () => { if (!drag) return; const changed = drag.from !== pts; drag = null; show(); if (changed) send(); });
on('pointerout', e => { if (!drag && at && !board.contains(e.relatedTarget)) { at = null; show(); } });
on('keydown', e => {
  const len = e.target.closest('.len');
  if (len && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); return type(+len.dataset.wall); }
  if (e.target !== board) return;
  const step = {ArrowLeft: [-GRID, 0], ArrowRight: [GRID, 0], ArrowUp: [0, -GRID], ArrowDown: [0, GRID]}[e.key];
  if (step && !closed) { at = (at ?? pts.at(-1) ?? [0, 0]).map((v, i) => snap(v, GRID) + step[i]); show(); }
  else if (e.key === 'Enter' && at) click(at);
  else if (e.key === 'Backspace') undo();
  else return;
  e.preventDefault();
});

function look() { // is there a new board in the sheet? Gradio may fill the old elements again: then the tip is empty, as Python writes it
  const now = element.querySelector('svg.board');
  if (now === board && (!now || element.querySelector('.tip span').textContent)) return;
  board = now; drag = at = typing = null;
  if (board) { pts = JSON.parse(board.dataset.corners); closed = pts.length > 3; show(); }
}
new MutationObserver(look).observe(element, {childList: true, subtree: true});
look();
