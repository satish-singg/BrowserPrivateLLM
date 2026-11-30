// main.mjs - the page: model setup and the chat view. All work happens in worker.mjs.
import { QWEN3_SAMPLING, splitThinking } from './chat.mjs';

const $ = (id) => document.getElementById(id);
const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
const messages = [];              // the conversation: { role, content }
let current = null, loaded = false, generating = false, storedModels = [];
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
    if (m.verified) { b.textContent = 'Load'; b.className = 'primary'; b.onclick = () => { setError(); worker.postMessage({ type: 'load', from: 'opfs', id: m.id }); }; }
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

function addMessage(role, text = '') {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  if (role === 'assistant') div.innerHTML = '<div class="think" hidden></div><div class="answer"></div><div class="stats"></div>';
  else div.textContent = text;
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

function send() {
  const text = $('input').value.trim();
  if (!text || !loaded || generating) return;
  $('input').value = '';
  messages.push({ role: 'user', content: text });
  addMessage('user', text);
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
      $('input').focus();
      break;
    case 'unloaded': loaded = false; setBusy(false); $('modelInfo').textContent = ''; break;
    case 'token': current.text += m.text; drawAssistant(); break;
    case 'done': {
      const s = m.stats;
      messages.push({ role: 'assistant', content: current.text });
      current.div.querySelector('.stats').textContent = `${s.tokens} tokens at ${s.tokensPerSecond.toFixed(1)} tokens/s; prompt ${s.promptTokens} tokens ` +
        `(${s.promptTokens - s.reused} computed in ${s.prefillSeconds.toFixed(1)} s); context ${s.contextUsed} / 4096${s.stopped ? '; stopped' : ''}`;
      setBusy(false);
      break;
    }
    case 'error':
      setError(m.message);
      if (current && generating) { current.div.remove(); messages.pop(); current = null; }
      setBusy(false);
      break;
  }
};

$('send').onclick = send;
$('input').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } });
$('stop').onclick = () => worker.postMessage({ type: 'stop' });
$('newChat').onclick = () => { if (generating) return; messages.length = 0; $('chat').textContent = ''; worker.postMessage({ type: 'reset' }); };
$('file').onchange = () => { const f = $('file').files[0]; if (f) { setError(); worker.postMessage({ type: 'load', from: 'file', file: f }); } };
worker.postMessage({ type: 'init' });
