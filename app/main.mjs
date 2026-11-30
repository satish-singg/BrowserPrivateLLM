// main.mjs - the page: model setup and the chat view. All work happens in worker.mjs.
import { QWEN3_SAMPLING, splitThinking, messageWithFiles, decodeAttachment, ATTACH_LIMITS } from './chat.mjs';

const $ = (id) => document.getElementById(id);
const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
const messages = [];              // the conversation: { role, content }
let loaded = false, storedModels = [], readingFiles = false;
let pending = null;               // the running worker request: { rid, op }
let turn = null;                  // the message being answered: { rid, raw, files, userMsg, userDiv, div, text }
const attached = [];              // { name, size, text } waiting to go with the next message
const MiB = (b) => (b / 2 ** 20).toFixed(0);
let nextRid = 1;

function request(type, fields = {}) {
  const rid = nextRid++;
  pending = { rid, op: type };
  worker.postMessage({ type, rid, ...fields });
  refresh();
  return rid;
}

function setError(t) { $('err').textContent = t || ''; }
function refresh() {
  const generating = pending?.op === 'generate';
  const working = !!pending;
  $('send').disabled = working || !loaded || readingFiles;
  $('input').disabled = !loaded;
  $('stop').disabled = !generating;
  $('cancel').hidden = !(pending && (pending.op === 'download' || pending.op === 'load'));
  $('attachBtn').disabled = readingFiles;
  $('newChat').disabled = working;
  for (const b of $('storedRow').querySelectorAll('button')) b.disabled = working;
  $('file').disabled = working;
}
function progress(phase, done, total) {
  $('progressBox').hidden = false;
  $('progress').value = total ? done / total : 0;
  const what = { download: 'Downloading', verify: 'Verifying SHA-256 of', load: 'Loading' }[phase];
  $('progressText').textContent = `${what} the model: ${MiB(done)} / ${MiB(total)} MiB`;
}

function renderStored() {
  const list = $('storedRow');
  list.textContent = '';
  for (const m of storedModels) {
    const row = document.createElement('div');
    row.className = 'row model';
    list.append(row);
    const span = document.createElement('span');
    span.textContent = m.verified ? `${m.name}: stored in this browser (${MiB(m.total)} MiB, verified)` :
      m.size ? `${m.name}: ${MiB(m.size)} of ${MiB(m.total)} MiB downloaded` : `${m.name}: ${MiB(m.total)} MiB download from Hugging Face${m.note ? `, ${m.note}` : ''}`;
    row.append(span);
    const b = document.createElement('button');
    if (m.verified) { b.textContent = 'Load'; b.className = 'primary'; b.onclick = () => { setError(); request('load', { from: 'opfs', id: m.id, nCtx: +$('nCtx').value }); }; }
    else { b.textContent = m.size ? 'Resume download' : 'Download'; b.onclick = async () => {
      setError();
      try { await navigator.storage.persist(); } catch { /* best effort */ }
      request('download', { id: m.id });
    }; }
    row.append(b);
    if (m.size) {
      const d = document.createElement('button');
      d.textContent = 'Delete'; d.onclick = () => { setError(); request('delete', { id: m.id }); };
      row.append(d);
    }
  }
  refresh();
}

function addMessage(role, text = '', files = []) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  if (role === 'assistant') div.innerHTML = '<div class="think" hidden></div><div class="answer"></div><div class="stats"></div>';
  else {
    if (files.length) {
      const f = document.createElement('div');
      f.className = 'files';
      f.textContent = 'Attached: ' + files.map((x) => `${x.name} (${(x.size / 1024).toFixed(1)} KB)`).join(', ');
      div.append(f);
    }
    div.append(document.createTextNode(text));
  }
  $('chat').append(div);
  div.scrollIntoView({ block: 'end' });
  return div;
}

function drawAssistant() {
  const { thinking, answer } = splitThinking(turn.text);
  const t = turn.div.querySelector('.think');
  t.hidden = !thinking; t.textContent = thinking;
  turn.div.querySelector('.answer').textContent = answer;
  turn.div.scrollIntoView({ block: 'end' });
}

function renderChips() {
  const c = $('chips');
  c.textContent = '';
  attached.forEach((f, i) => {
    const chip = document.createElement('span');
    chip.className = 'chip';
    chip.textContent = `${f.name} (${(f.size / 1024).toFixed(1)} KB)`;
    const x = document.createElement('button');
    x.textContent = '×'; x.title = 'Remove'; x.onclick = () => { attached.splice(i, 1); renderChips(); };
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

function send() {
  const raw = $('input').value;
  const text = raw.trim();
  if ((!text && !attached.length) || !loaded || pending || readingFiles) return;
  const files = attached.splice(0);
  $('input').value = '';
  renderChips();
  const userMsg = { role: 'user', content: messageWithFiles(text, files) };
  messages.push(userMsg);
  const userDiv = addMessage('user', text, files);
  const thinking = $('thinking').checked;
  const sampling = $('sampling').value === 'greedy' ? { greedy: true } : (thinking ? QWEN3_SAMPLING.thinking : QWEN3_SAMPLING.plain);
  turn = { raw, files, userMsg, userDiv, div: addMessage('assistant'), text: '' };
  turn.rid = request('generate', { messages, thinking, sampling, maxTokens: Math.max(16, Math.min(3000, +$('maxTokens').value || 512)) });
}

// Take back the current turn: its message and nodes go, and what was typed and attached comes back.
function withdraw() {
  const i = messages.indexOf(turn.userMsg);
  if (i >= 0) messages.splice(i, 1);
  turn.userDiv.remove(); turn.div.remove();
  if (!$('input').value) $('input').value = turn.raw;
  attached.unshift(...turn.files);
  renderChips();
  turn = null;
}

worker.onmessage = (e) => {
  const m = e.data;
  const mine = !!pending && m.rid === pending.rid;
  const isTurn = turn && m.rid === turn.rid;
  switch (m.type) {
    case 'ready': $('engineInfo').textContent = `engine: WebAssembly ${m.build === 'simd' ? 'SIMD128' : 'scalar'}, one thread`; break;
    case 'stored': storedModels = m.models; renderStored(); break;
    case 'progress': progress(m.phase, m.done, m.total); break;
    case 'downloaded': $('progressText').textContent = 'Downloaded and verified.'; break;
    case 'loaded':
      loaded = true;
      $('progressBox').hidden = true;
      $('modelInfo').textContent = `${m.name}: ${m.hp.nLayer} layers, width ${m.hp.nEmbd}, vocabulary ${m.hp.nVocab}; loaded in ${m.seconds.toFixed(1)} s; ` +
        `context ${m.nCtx} tokens${m.nCtx < m.requestedCtx ? ` (the model's trained context; ${m.requestedCtx} was asked for)` : ''}; ` +
        `${MiB(m.memoryMiB * 2 ** 20)} MiB of WebAssembly memory`;
      $('input').focus();
      break;
    case 'unloaded': loaded = false; $('modelInfo').textContent = ''; break;
    case 'prompt': if (isTurn) turn.div.querySelector('.stats').textContent = `reading the prompt: ${m.done} / ${m.total} tokens`; break;
    case 'token': if (isTurn) { turn.div.querySelector('.stats').textContent = ''; turn.text += m.text; drawAssistant(); } break;
    case 'done': {
      if (!isTurn) break;
      const s = m.stats;
      if (s.stopped && !turn.text) { withdraw(); break; }     // stopped before any answer: as if it was never sent
      messages.push({ role: 'assistant', content: turn.text });
      turn.div.querySelector('.stats').textContent = `${s.tokens} tokens at ${s.tokensPerSecond.toFixed(1)} tokens/s; prompt ${s.promptTokens} tokens ` +
        `(${s.promptTokens - s.reused} computed in ${s.prefillSeconds.toFixed(1)} s); context ${s.contextUsed} / ${s.nCtx}${s.stopped ? '; stopped' : ''}`;
      turn = null;
      break;
    }
    case 'error':
      if (!(m.stopped && m.op !== 'generate')) setError(m.message);
      else $('progressText').textContent = m.message.replace(/^./, (c) => c.toUpperCase()) + (m.op === 'download' ? '; it can be resumed' : '');
      if (m.op === 'generate' && isTurn) withdraw();
      if (m.op === 'load' || m.op === 'download') $('progressBox').hidden = !m.stopped;
      break;
  }
  if (mine && m.type === 'finished') {
    const failed = pending.failed;
    pending = null;
    if (m.op === 'download' && failed) request('stored');   // show how much is stored, to resume
  } else if (mine && m.type === 'error') pending.failed = true;
  refresh();
};

$('send').onclick = send;
$('input').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } });
$('stop').onclick = () => worker.postMessage({ type: 'stop' });
$('cancel').onclick = () => worker.postMessage({ type: 'stop' });
$('newChat').onclick = () => { if (pending) return; messages.length = 0; $('chat').textContent = ''; request('reset'); };
$('file').onchange = () => { const f = $('file').files[0]; $('file').value = ''; if (f) { setError(); request('load', { from: 'file', file: f, nCtx: +$('nCtx').value }); } };
$('attachBtn').onclick = () => $('attach').click();
$('attach').onchange = async () => { const files = [...$('attach').files]; $('attach').value = ''; await attachFiles(files); };
const carriesFiles = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
document.addEventListener('dragover', (e) => { if (carriesFiles(e)) e.preventDefault(); });
document.addEventListener('drop', (e) => { if (!carriesFiles(e)) return; e.preventDefault(); if (e.dataTransfer.files.length) attachFiles([...e.dataTransfer.files]); });

// start: the engine, then what is stored
(async () => {
  const rid = request('init');
  await new Promise((r) => { const h = (e) => { if (e.data.rid === rid && e.data.type === 'finished') { worker.removeEventListener('message', h); r(); } }; worker.addEventListener('message', h); });
  request('stored');
})();
