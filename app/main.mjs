// main.mjs - the page: model setup and the chat view. All work happens in worker.mjs.
import { QWEN3_SAMPLING, splitThinking } from './chat.mjs';

const $ = (id) => document.getElementById(id);
const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
const messages = [];              // the conversation: { role, content }
let lastSent = null;              // what the last message held, restored if it fails
let current = null, loaded = false, generating = false, storedModels = [], nCtx = 8192;
const attached = [];              // { name, size, text } waiting to go with the next message
const MAX_FILE_BYTES = 2 << 20;
const MiB = (b) => (b / 2 ** 20).toFixed(0);

function setError(t) { $('err').textContent = t || ''; }
function setBusy(b) {
  generating = b;
  $('send').disabled = b || !loaded; $('input').disabled = b || !loaded; $('stop').disabled = !b;
}
function progress(phase, done, total) {
  $('progressBox').hidden = false;
  $('progress').value = total ? done / total : 0;
  const what = { download: 'Downloading', verify: 'Verifying SHA-256 of', load: 'Loading' }[phase];
  $('progressText').textContent = `${what} the model: ${MiB(done)} / ${MiB(total)} MiB`;
}

function renderStored() {
  const row = $('storedRow');
  row.textContent = '';
  for (const m of storedModels) {
    const span = document.createElement('span');
    span.textContent = m.verified ? `${m.name}: stored in this browser (${MiB(m.total)} MiB, verified)` :
      m.size ? `${m.name}: ${MiB(m.size)} of ${MiB(m.total)} MiB downloaded` : `${m.name} (${MiB(m.total)} MiB download from Hugging Face)`;
    row.append(span);
    const b = document.createElement('button');
    if (m.verified) { b.textContent = 'Load'; b.className = 'primary'; b.onclick = () => { setError(); worker.postMessage({ type: 'load', from: 'opfs', id: m.id, nCtx: +$('nCtx').value }); }; }
    else { b.textContent = m.size ? 'Resume download' : 'Download'; b.onclick = async () => {
      setError();
      try { await navigator.storage.persist(); } catch { /* best effort */ }
      worker.postMessage({ type: 'download', id: m.id });
    }; }
    row.append(b);
    if (m.size) {
      const d = document.createElement('button');
      d.textContent = 'Delete'; d.onclick = () => worker.postMessage({ type: 'delete', id: m.id });
      row.append(d);
    }
  }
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
  const { thinking, answer } = splitThinking(current.text);
  const t = current.div.querySelector('.think');
  t.hidden = !thinking; t.textContent = thinking;
  current.div.querySelector('.answer').textContent = answer;
  current.div.scrollIntoView({ block: 'end' });
}

// Attached files go into the message as text, each in a fenced block under its name, before the question.
function withFiles(text, files) {
  if (!files.length) return text;
  const blocks = files.map((f) => `File: ${f.name}\n\`\`\`\n${f.text.replace(/\s+$/, '')}\n\`\`\``).join('\n\n');
  return `${blocks}\n\n${text || 'Summarise the attached file' + (files.length > 1 ? 's' : '') + '.'}`;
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
  for (const f of list) {
    if (f.size > MAX_FILE_BYTES) { setError(`${f.name} is ${MiB(f.size)} MiB; files up to 2 MiB of text can be attached`); continue; }
    const bytes = new Uint8Array(await f.arrayBuffer());
    if (bytes.subarray(0, 8192).includes(0)) { setError(`${f.name} is not a text file (PDF and Word files are not supported yet)`); continue; }
    attached.push({ name: f.name, size: f.size, text: new TextDecoder().decode(bytes) });
  }
  renderChips();
}

function send() {
  const text = $('input').value.trim();
  if ((!text && !attached.length) || !loaded || generating) return;
  $('input').value = '';
  const files = attached.splice(0);
  lastSent = { text, files };
  renderChips();
  messages.push({ role: 'user', content: withFiles(text, files) });
  addMessage('user', text, files);
  current = { div: addMessage('assistant'), text: '' };
  const thinking = $('thinking').checked;
  const sampling = $('sampling').value === 'greedy' ? { greedy: true } : (thinking ? QWEN3_SAMPLING.thinking : QWEN3_SAMPLING.plain);
  setBusy(true);
  worker.postMessage({ type: 'generate', messages, thinking, sampling, maxTokens: Math.max(16, Math.min(3000, +$('maxTokens').value || 512)) });
}

worker.onmessage = (e) => {
  const m = e.data;
  switch (m.type) {
    case 'ready': $('engineInfo').textContent = `engine: WebAssembly ${m.build === 'simd' ? 'SIMD128' : 'scalar'}, one thread`; worker.postMessage({ type: 'stored' }); break;
    case 'stored': storedModels = m.models; renderStored(); break;
    case 'progress': progress(m.phase, m.done, m.total); break;
    case 'downloaded': $('progressText').textContent = 'Downloaded and verified.'; break;
    case 'loaded':
      loaded = true; setBusy(false);
      $('progressBox').hidden = true;
      $('modelInfo').textContent = `${m.name}: ${m.hp.nLayer} layers, width ${m.hp.nEmbd}, vocabulary ${m.hp.nVocab}; loaded in ${m.seconds.toFixed(1)} s; ` +
        `context ${m.nCtx} tokens; ${MiB(m.memoryMiB * 2 ** 20)} MiB of WebAssembly memory`;
      nCtx = m.nCtx;
      $('input').focus();
      break;
    case 'unloaded': loaded = false; setBusy(false); $('modelInfo').textContent = ''; break;
    case 'prompt': current.div.querySelector('.stats').textContent = `reading the prompt: ${m.done} / ${m.total} tokens`; break;
    case 'token': current.div.querySelector('.stats').textContent = ''; current.text += m.text; drawAssistant(); break;
    case 'done': {
      const s = m.stats;
      if (current.text) messages.push({ role: 'assistant', content: current.text });
      current.div.querySelector('.stats').textContent = `${s.tokens} tokens at ${s.tokensPerSecond.toFixed(1)} tokens/s; prompt ${s.promptTokens} tokens ` +
        `(${s.promptTokens - s.reused} computed in ${s.prefillSeconds.toFixed(1)} s); context ${s.contextUsed} / ${s.nCtx}${s.stopped ? '; stopped' : ''}`;
      setBusy(false);
      break;
    }
    case 'error':
      setError(m.message);
      if (current && generating) {
        current.div.remove(); current.div.previousElementSibling?.remove(); messages.pop(); current = null;
        if (lastSent) { $('input').value = lastSent.text; attached.push(...lastSent.files); renderChips(); }
      }
      setBusy(false);
      break;
  }
};

$('send').onclick = send;
$('input').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } });
$('stop').onclick = () => worker.postMessage({ type: 'stop' });
$('newChat').onclick = () => { if (generating) return; messages.length = 0; $('chat').textContent = ''; worker.postMessage({ type: 'reset' }); };
$('file').onchange = () => { const f = $('file').files[0]; if (f) { setError(); worker.postMessage({ type: 'load', from: 'file', file: f, nCtx: +$('nCtx').value }); } };
$('attachBtn').onclick = () => $('attach').click();
$('attach').onchange = async () => { await attachFiles([...$('attach').files]); $('attach').value = ''; };
document.addEventListener('dragover', (e) => e.preventDefault());
document.addEventListener('drop', (e) => { e.preventDefault(); if (e.dataTransfer?.files?.length) attachFiles([...e.dataTransfer.files]); });
worker.postMessage({ type: 'init' });
