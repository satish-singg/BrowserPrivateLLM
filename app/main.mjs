// main.mjs - the page: model setup and the chat view. All work happens in worker.mjs.
import { QWEN3_SAMPLING, SMOLLM2_SAMPLING, splitThinking, messageWithFiles, decodeAttachment, ATTACH_LIMITS, pickModel } from './chat.mjs';
import { parseMarkdown, toDom } from './markdown.mjs';

// The site's own address: Cloudflare's project address forwards to it (preview deployments do not).
if (location.hostname === 'quantum-rishi.pages.dev') location.replace(`https://quantum-rishi.in${location.pathname.replace(/^\/app(\/|$)/, '/')}${location.search}`);

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
const messages = [];              // the conversation: { role, content }
let loaded = null;                // { id, name, short, nCtx, chat, thinking, build, threads } of the loaded model
let storedModels = [], readingFiles = false, setupOpen = true;
let pending = null;               // the running worker request: { rid, op, label }
let turn = null;                  // the message being answered
let rate = null;                  // download speed: { phase, t0, d0 }
const attached = [];              // { name, size, text } waiting to go with the next message
const MiB = (b) => (b / 2 ** 20).toFixed(0);
const KB = (b) => (b < 2 ** 20 ? `${(b / 1024).toFixed(1)} KB` : `${(b / 2 ** 20).toFixed(1)} MiB`);
let nextRid = 1;
const TOUCH = matchMedia('(pointer: coarse)').matches;      // phones and tablets: a shorter hint, no keyboard shortcuts

// The default model (the one loaded when the page opens) is remembered in this browser only.
const PREF_KEY = 'bpl.defaultModel';
const getPref = () => { try { return localStorage.getItem(PREF_KEY); } catch { return null; } };
const setPref = (id) => { try { localStorage.setItem(PREF_KEY, id); } catch { /* storage unavailable: no default kept */ } };
let autoLoadDone = false;           // the model is loaded automatically once, when the page opens
let justDownloaded = null;          // a model whose download just finished, loaded next if none is loaded
const loadStored = (m) => request('load', { from: 'opfs', id: m.id, nCtx: +$('nCtx').value }, m.name);

const SUGGESTIONS = [
  ['Explain a concept', 'How does public-key encryption work? Explain it simply, with an example.'],
  ['Write code', 'Write a Python function that checks whether a string is a palindrome, with a few tests.'],
  ['Draft a message', 'Write a short, polite email asking my manager for a day off next Friday.'],
  ['Brainstorm', 'Give me five ideas for a weekend project with a Raspberry Pi.'],
];

// The progress box sits inside the card of the model being downloaded or loaded (a file picked from the
// computer has no card: then it sits below the list).
const progressBox = document.getElementById('progressBox');
let progressFor = null;
function placeProgress() {
  const card = progressFor && $('storedRow').querySelector(`.card[data-id="${CSS.escape(progressFor)}"]`);
  if (card) { if (progressBox.parentNode !== card) card.append(progressBox); }
  else if (progressBox.previousElementSibling !== $('storedRow')) $('storedRow').after(progressBox);
}

function request(type, fields = {}, label = '') {
  const rid = nextRid++;
  pending = { rid, op: type, label };
  if (type === 'download' || type === 'load') {
    // the progress, with Cancel, shows at once (before the first bytes arrive)
    progressFor = fields.from === 'file' ? null : fields.id; placeProgress();
    progressBox.hidden = false; rate = null;
    $('progress').value = 0; $('progressFill').style.width = '0%';
    $('progressText').textContent = `${type === 'download' ? 'Starting the download of' : 'Loading'} ${label || 'the model'}…`;
  }
  worker.postMessage({ type, rid, ...fields });
  refresh();
  return rid;
}

function setError(t) { $('err').textContent = t || ''; }

function showSetup(open) {
  setupOpen = open;
  refresh();
  if (open) window.scrollTo({ top: 0, behavior: 'smooth' });
}

const engineText = (b, threads) => `Engine: WebAssembly ${b === 'simd' ? 'SIMD128' : 'scalar'}, ${threads > 1 ? `${threads} threads` : 'one thread'}`;

function refresh() {
  const generating = pending?.op === 'generate';
  const working = !!pending;
  $('send').disabled = working || !loaded || readingFiles;
  $('send').hidden = generating;
  $('stop').hidden = !generating;
  $('stop').disabled = !generating;
  $('input').disabled = !loaded;
  $('input').placeholder = loaded ? (TOUCH ? 'Message' : `Message ${loaded.short}  (Enter to send, Shift+Enter for a new line)`) : 'Load a model to start chatting';
  $('cancel').hidden = !(pending && (pending.op === 'download' || pending.op === 'load'));
  progressBox.classList.toggle('running', !$('cancel').hidden);
  $('attachBtn').disabled = readingFiles;
  // the Think chip only for a model with a thinking mode (Qwen3; not SmolLM2)
  document.querySelector('.chip-toggle').hidden = !!loaded && !loaded.thinking;
  $('newChat').disabled = working || (!messages.length && !turn);
  for (const b of $('storedRow').querySelectorAll('.card .actions button')) b.disabled = working;   // not Cancel
  $('file').disabled = working;
  $('setup').hidden = !(setupOpen || !loaded);
  $('closeSetup').hidden = !loaded;
  $('empty').hidden = !(loaded && !messages.length && !turn && $('setup').hidden);
  const st = $('status');
  st.classList.toggle('ready', !!loaded && !working);
  st.classList.toggle('busy', working && pending.op !== 'init' && pending.op !== 'stored');
  $('statusText').textContent =
    pending?.op === 'download' ? 'Downloading…' : pending?.op === 'load' ? 'Loading the model…' :
    generating ? `${loaded.short} · writing…` :
    loaded ? `${loaded.short} · ${(loaded.nCtx / 1024).toFixed(0)}K context` : 'No model loaded';
}

function progress(phase, done, total) {
  progressBox.hidden = false;
  $('progress').value = total ? done / total : 0;
  $('progressFill').style.width = `${total ? (100 * done) / total : 0}%`;
  const now = performance.now();
  if (!rate || rate.phase !== phase) rate = { phase, t0: now, d0: done };
  let extra = '';
  const dt = (now - rate.t0) / 1000;
  if (phase === 'download' && dt > 1.5 && done > rate.d0) {
    const bps = (done - rate.d0) / dt, left = (total - done) / bps;
    extra = ` · ${(bps / 1e6).toFixed(1)} MB/s · ${left > 90 ? `${Math.round(left / 60)} min` : `${Math.max(1, Math.round(left))} s`} left`;
  }
  const what = { download: 'Downloading', verify: 'Checking the download of', load: 'Loading' }[phase];
  $('progressText').textContent = `${what} ${pending?.label || 'the model'}: ${MiB(done)} / ${MiB(total)} MiB${extra}`;
}

function renderStored() {
  const list = $('storedRow');
  list.after(progressBox);                         // out of the cards before they are rebuilt
  list.textContent = '';
  const biggest = Math.max(1, ...storedModels.map((m) => m.total));
  for (const m of storedModels) {
    const isLoaded = !!loaded && loaded.id === m.id;
    const card = el('div', 'card' + (isLoaded ? ' loaded' : ''));
    card.dataset.id = m.id;
    const name = el('div', 'name', m.family || m.name);
    if (m.quant) name.append(el('span', 'badge', m.quant));
    if (isLoaded) name.append(el('span', 'badge ok', 'loaded'));
    else if (m.verified) name.append(el('span', 'badge ok', 'stored'));
    const nStored = storedModels.filter((x) => x.verified).length;
    const isDefault = nStored > 1 && pickModel(storedModels, getPref())?.id === m.id;
    if (isDefault) name.append(el('span', 'badge', 'default'));
    const meta = el('div', 'meta', m.verified ? 'Stored in this browser · verified' :
      m.size ? `${MiB(m.size)} of ${MiB(m.total)} MiB downloaded · can be resumed` : '');
    meta.hidden = !meta.textContent;
    const size = el('div', 'size');
    const track = el('div', 'track'), fill = el('div', 'fill' + (m.verified ? ' stored' : ''));
    fill.style.width = `${(100 * m.total) / biggest}%`;
    track.append(fill);
    size.append(track, el('span', '', `${MiB(m.total)} MiB`));
    // the memory it takes with the chosen context (its trained context at most): weights and fp16 KV cache
    if (m.kvPerToken) {
      const ctx = Math.min(+$('nCtx').value, m.ctx || Infinity);
      const need = el('span', 'need', `needs about ${((m.total + m.kvPerToken * ctx) / 1e9).toFixed(1)} GB with a ${ctx / 1024}K context`);
      need.title = 'Memory this model uses in the browser: its weights and the cache of the conversation';
      size.append(need);
    }
    const actions = el('div', 'actions');
    const b = el('button', 'primary');
    b.type = 'button';
    if (m.verified) {
      b.textContent = 'Load';
      b.onclick = () => { setError(); loadStored(m); };
      b.hidden = isLoaded;
    } else {
      b.textContent = m.size ? 'Resume download' : 'Download';
      b.onclick = async () => {
        setError();
        try { await navigator.storage.persist(); } catch { /* best effort */ }
        request('download', { id: m.id }, m.name);
      };
    }
    actions.append(b);
    if (m.verified && nStored > 1 && !isDefault) {
      const d = el('button', '', 'Make default');
      d.type = 'button'; d.title = 'Load this model automatically when the page opens';
      d.onclick = () => { setPref(m.id); renderStored(); };
      actions.append(d);
    }
    if (m.size) {
      const d = el('button', 'danger', 'Delete');
      d.type = 'button'; d.title = 'Remove the stored file from this browser';
      d.onclick = () => { setError(); request('delete', { id: m.id }); };
      actions.append(d);
    }
    card.append(name, actions, meta, size);
    list.append(card);
  }
  placeProgress();
  refresh();
}

// ---- chat view

const nearBottom = () => window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 260;

function addUser(text, files) {
  const div = el('div', 'msg user');
  if (files.length) div.append(el('div', 'files', 'Attached: ' + files.map((x) => `${x.name} (${KB(x.size)})`).join(', ')));
  div.append(document.createTextNode(text));
  $('chat').append(div);
  div.scrollIntoView({ block: 'end', behavior: 'smooth' });
  return div;
}

function addAssistant() {
  const div = el('div', 'msg assistant');
  const think = el('details', 'think');
  think.hidden = true;
  think.append(el('summary', '', 'Thinking…'), el('div', 'thought'));
  think.querySelector('summary').addEventListener('click', () => { if (turn?.div === div) turn.userToggled = true; });
  const answer = el('div', 'answer');
  const typing = el('span', 'typing');
  typing.append(el('i'), el('i'), el('i'));
  answer.append(typing);
  const foot = el('div', 'foot');
  const copy = el('button', 'copy');
  copy.type = 'button'; copy.hidden = true; copy.title = 'Copy the answer as Markdown';
  copy.append(svgIcon('M7 7h9v9H7zM4 13V4h9', 'ic-copy'), svgIcon('M4 10.5l4 4 8-9', 'ic-done'), el('span', 'label', 'Copy'));
  const stats = el('span', 'stats');
  stats.onclick = () => stats.classList.toggle('full');   // on phones: show or hide the details
  foot.append(stats, copy);
  div.append(think, answer, foot);
  $('chat').append(div);
  div.scrollIntoView({ block: 'end', behavior: 'smooth' });
  return div;
}

// A small line-drawn icon (fixed paths, never model text).
function svgIcon(d, cls) {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg'), path = document.createElementNS(NS, 'path');
  svg.setAttribute('viewBox', '0 0 20 20'); svg.setAttribute('aria-hidden', 'true'); svg.setAttribute('class', cls);
  path.setAttribute('d', d); path.setAttribute('fill', 'none'); path.setAttribute('stroke', 'currentColor');
  path.setAttribute('stroke-width', '1.6'); path.setAttribute('stroke-linecap', 'round'); path.setAttribute('stroke-linejoin', 'round');
  svg.append(path);
  return svg;
}

function copyText(text, button) {
  const target = button.querySelector('.label') || button;
  const label = target.textContent;
  const done = (ok) => {
    target.textContent = ok ? 'Copied' : 'Copy failed'; button.classList.toggle('copied', ok);
    setTimeout(() => { target.textContent = label; button.classList.remove('copied'); }, 1400);
  };
  if (navigator.clipboard) navigator.clipboard.writeText(text).then(() => done(true), () => done(false));
  else done(false);
}

// Draw a reply: the reasoning (if any) folded in a details box, the answer as Markdown.
function renderAnswer(t, final) {
  const { thinking, answer } = splitThinking(t.text);
  const think = t.div.querySelector('.think');
  if (thinking) {
    think.hidden = false;
    think.querySelector('.thought').textContent = thinking;
    if (!t.thinkEnd && (answer || final)) t.thinkEnd = performance.now();
    if (!t.userToggled) think.open = !t.thinkEnd;           // open while it thinks, folded once it answers
    think.querySelector('summary').textContent = t.thinkEnd ? `Thought for ${Math.max(1, Math.round((t.thinkEnd - t.t0) / 1000))} s` : 'Thinking…';
  }
  const box = t.div.querySelector('.answer');
  if (answer || final) box.replaceChildren(toDom(document, parseMarkdown(answer), { onCopy: copyText }));
  else if (thinking) box.replaceChildren();
  return answer;
}

let drawQueued = false;
function drawAssistant() {
  if (drawQueued) return;
  drawQueued = true;
  requestAnimationFrame(() => {
    drawQueued = false;
    if (!turn) return;
    const stick = nearBottom();
    renderAnswer(turn, false);
    if (stick) window.scrollTo({ top: document.documentElement.scrollHeight });
  });
}

function renderChips() {
  const c = $('chips');
  c.textContent = '';
  attached.forEach((f, i) => {
    const chip = el('span', 'chip', `${f.name} · ${KB(f.size)}`);
    const x = el('button', '', '×');
    x.type = 'button'; x.title = 'Remove'; x.onclick = () => { attached.splice(i, 1); renderChips(); };
    chip.append(x);
    c.append(chip);
  });
}

async function attachFiles(list) {
  setError();
  readingFiles = true; refresh();
  const problems = [];
  try {
    for (const f of list) {
      const total = attached.reduce((s, x) => s + x.size, 0);
      if (attached.length >= ATTACH_LIMITS.files) { problems.push(`${f.name}: at most ${ATTACH_LIMITS.files} files can be attached`); continue; }
      if (f.size > ATTACH_LIMITS.fileBytes) { problems.push(`${f.name} is ${MiB(f.size)} MiB; files up to 2 MiB of text can be attached`); continue; }
      if (total + f.size > ATTACH_LIMITS.totalBytes) { problems.push(`${f.name}: the attached files would exceed 4 MiB in all`); continue; }
      const r = decodeAttachment(new Uint8Array(await f.arrayBuffer()));
      if (r.error) { problems.push(`${f.name} ${r.error}`); continue; }
      attached.push({ name: f.name, size: f.size, text: r.text });
    }
  } finally { readingFiles = false; }
  setError(problems.join('; '));
  renderChips();
  refresh();
}

function grow() {
  const t = $('input');
  t.style.height = 'auto';
  t.style.height = `${Math.min(240, t.scrollHeight)}px`;
}

function send() {
  const raw = $('input').value;
  const text = raw.trim();
  if ((!text && !attached.length) || !loaded || pending || readingFiles) return;
  setError();
  // the message is built before anything is cleared, so a failure leaves the text and files where they were
  let content;
  try { content = messageWithFiles(text, attached); } catch (e) { setError(`could not prepare the message: ${e.message}`); return; }
  const files = attached.splice(0);
  $('input').value = ''; grow();
  renderChips();
  const userMsg = { role: 'user', content };
  messages.push(userMsg);
  const userDiv = addUser(text, files);
  const thinking = loaded.thinking && $('thinking').checked;
  const sampling = $('sampling').value === 'greedy' ? { greedy: true } :
    loaded.chat === 'smollm2' ? SMOLLM2_SAMPLING : (thinking ? QWEN3_SAMPLING.thinking : QWEN3_SAMPLING.plain);
  turn = { raw, files, userMsg, userDiv, div: addAssistant(), text: '', t0: performance.now() };
  turn.rid = request('generate', { messages, thinking, sampling, maxTokens: Math.max(16, Math.min(3000, +$('maxTokens').value || 512)) });
}

// Take back the current turn: its message and nodes go, and what was typed and attached comes back.
function withdraw() {
  const i = messages.indexOf(turn.userMsg);
  if (i >= 0) messages.splice(i, 1);
  turn.userDiv.remove(); turn.div.remove();
  if (!$('input').value) { $('input').value = turn.raw; grow(); }
  attached.unshift(...turn.files);
  renderChips();
  turn = null;
}

function finishTurn(s) {
  const div = turn.div;
  const answer = renderAnswer(turn, true);
  messages.push({ role: 'assistant', content: turn.text });
  // the speed first; the prompt and context details after it (on phones a tap on the line shows them)
  div.querySelector('.stats').replaceChildren(
    el('span', 's-main', `${s.tokens} tokens at ${s.tokensPerSecond.toFixed(1)} tokens/s${s.stopped ? ' · stopped' : ''}`),
    el('span', 's-more', ` · prompt ${s.promptTokens} tokens (${s.promptTokens - s.reused} read in ${s.prefillSeconds.toFixed(1)} s) · context ${s.contextUsed} / ${s.nCtx}`));
  const copy = div.querySelector('.foot .copy');
  copy.hidden = !answer;
  copy.onclick = () => copyText(answer, copy);
  turn = null;
}

worker.onmessage = (e) => {
  const m = e.data;
  const mine = !!pending && m.rid === pending.rid;
  const isTurn = turn && m.rid === turn.rid;
  switch (m.type) {
    case 'ready': $('engineInfo').textContent = engineText(m.build, m.threads); break;
    case 'stored': storedModels = m.models; renderStored(); break;
    case 'progress':
      if (!setupOpen) showSetup(true);
      progress(m.phase, m.done, m.total);
      break;
    case 'downloaded': $('progressText').textContent = 'Downloaded. Load it to start chatting.'; rate = null; break;
    case 'loaded': {
      const c = m.id && storedModels.find((x) => x.id === m.id);
      loaded = { id: m.id, name: m.name, short: c ? `${c.family || c.name}${c.quant ? ` ${c.quant.split(' ')[0]}` : ''}` : m.name.replace(/\.gguf$/i, ''), nCtx: m.nCtx,
        chat: m.chat, thinking: m.thinking, build: m.build, threads: m.threads };
      progressBox.hidden = true; rate = null;
      $('engineInfo').textContent = engineText(m.build, m.threads);
      $('modelInfo').textContent = `Loaded ${m.name}: ${m.hp.nLayer} layers, width ${m.hp.nEmbd}, vocabulary ${m.hp.nVocab}; loaded in ${m.seconds.toFixed(1)} s; ` +
        `context ${m.nCtx} tokens${m.nCtx < m.requestedCtx ? ` (the model's trained context; ${m.requestedCtx} was asked for)` : ''}; ` +
        `uses ${MiB(m.memoryMiB * 2 ** 20)} MiB of memory in this browser`;
      setupOpen = false;
      renderStored();
      $('input').focus();
      break;
    }
    case 'unloaded': loaded = null; $('modelInfo').textContent = ''; renderStored(); break;
    case 'prompt': if (isTurn) turn.div.querySelector('.stats').textContent = `reading the prompt: ${m.done} / ${m.total} tokens`; break;
    case 'token': if (isTurn) { turn.div.querySelector('.stats').textContent = ''; turn.text += m.text; drawAssistant(); } break;
    case 'done':
      if (loaded && m.threads && m.threads !== loaded.threads) { loaded.threads = m.threads; $('engineInfo').textContent = engineText(loaded.build, m.threads); }
      if (!isTurn) break;
      // stopped before any answer (also while still thinking): as if never sent, so no half-finished
      // reasoning goes into the conversation
      if (m.stats.stopped && !splitThinking(turn.text).answer.trim()) { withdraw(); break; }
      finishTurn(m.stats);
      break;
    case 'error':
      if (!(m.stopped && m.op !== 'generate')) setError(m.message);
      else $('progressText').textContent = m.message.replace(/^./, (c) => c.toUpperCase()) + (m.op === 'download' ? '; it can be resumed' : '');
      if (m.op === 'generate' && isTurn) withdraw();
      if (m.op === 'load' || m.op === 'download') { progressBox.hidden = !m.stopped; rate = null; setupOpen = true; }
      break;
  }
  if (mine && m.type === 'downloaded') justDownloaded = m.id;
  if (mine && m.type === 'finished') {
    const failed = pending.failed;
    pending = null;
    if (m.op === 'download' && failed) request('stored');   // show how much is stored, to resume
    else if (m.op === 'download' && justDownloaded) {     // a finished download: start using it (replacing any model loaded)
      const d = storedModels.find((x) => x.id === justDownloaded && x.verified);
      justDownloaded = null;
      if (d) loadStored(d);
    } else if (m.op === 'stored' && !autoLoadDone) {                    // the page opened: load the default
      autoLoadDone = true;
      const d = !loaded && pickModel(storedModels, getPref());
      if (d) loadStored(d);
    }
  } else if (mine && m.type === 'error') pending.failed = true;
  refresh();
};

// The worker itself failed (a script that did not load, or an error outside any request): say so, and
// leave nothing waiting.
function workerFailed(what) {
  setError(`The engine stopped: ${what}. Reload the page to start it again.`);
  $('engineInfo').textContent = 'Engine: not running';
  if (turn) withdraw();
  pending = null; loaded = null;
  refresh();
}
worker.onerror = (e) => { e.preventDefault(); workerFailed(e.message || 'the worker script failed'); };
worker.onmessageerror = () => workerFailed('a message from the worker could not be read');

// ---- wiring
// On phones sampling and the answer length open in a panel from the settings button (laptops always show them)
function showSettings(open) {
  $('box').classList.toggle('show-settings', open);
  $('settingsBtn').setAttribute('aria-expanded', String(open));
}
$('settingsBtn').onclick = (e) => { e.stopPropagation(); showSettings(!$('box').classList.contains('show-settings')); };
document.addEventListener('click', (e) => { if ($('box').classList.contains('show-settings') && !e.target.closest('#opts, #settingsBtn')) showSettings(false); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') showSettings(false); });
$('send').onclick = send;
$('input').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } });
$('input').addEventListener('input', grow);
$('stop').onclick = () => worker.postMessage({ type: 'stop' });
$('cancel').onclick = () => worker.postMessage({ type: 'stop' });
$('status').onclick = () => showSetup(!setupOpen || !loaded);
$('closeSetup').onclick = () => showSetup(false);
$('newChat').onclick = () => {
  if (pending) return;
  messages.length = 0; $('chat').textContent = ''; setError();
  request('reset');
  $('input').focus();
};
$('file').onchange = () => {
  const f = $('file').files[0];
  $('file').value = '';
  if (f) { setError(); request('load', { from: 'file', file: f, nCtx: +$('nCtx').value }, f.name); }
};
$('attachBtn').onclick = () => $('attach').click();
$('attach').onchange = async () => { const files = [...$('attach').files]; $('attach').value = ''; await attachFiles(files); };
for (const [title, prompt] of SUGGESTIONS) {
  const b = el('button');
  b.type = 'button';
  b.append(el('b', '', title), el('span', '', prompt));
  b.onclick = () => { $('input').value = prompt; grow(); send(); };
  $('suggestions').append(b);
}
const carriesFiles = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
document.addEventListener('dragover', (e) => { if (carriesFiles(e)) { e.preventDefault(); document.body.classList.add('dropping'); } });
document.addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('dropping'); });
document.addEventListener('drop', (e) => {
  document.body.classList.remove('dropping');
  if (!carriesFiles(e)) return;
  e.preventDefault();
  if (e.dataTransfer.files.length) attachFiles([...e.dataTransfer.files]);
});

// Opening a GGUF file from this computer is offered only when the app runs on this computer (the local
// server, 09_serve_app.sh), for trying other files; the public site offers its pinned, verified models.
const LOCAL = ['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);
$('fileField').hidden = !LOCAL;
document.querySelector('.options').classList.toggle('single', !LOCAL);

// Devices that report 4 GB of memory or less start with the smallest context.
if (navigator.deviceMemory && navigator.deviceMemory <= 4) $('nCtx').value = '4096';
$('nCtx').addEventListener('change', () => renderStored());   // the cards' memory figures follow the context

// start: the engine, then what is stored
(async () => {
  const rid = request('init');
  await new Promise((r) => { const h = (e) => { if (e.data.rid === rid && e.data.type === 'finished') { worker.removeEventListener('message', h); r(); } }; worker.addEventListener('message', h); });
  request('stored');
})();
