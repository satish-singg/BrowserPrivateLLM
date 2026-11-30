// chat.mjs - the Qwen3 chat template and token sampling, with no browser or Node APIs (tested in Node by
// tests/node/test_app_logic.mjs against the model's own Jinja template).

export const IM_START = '<|im_start|>', IM_END = '<|im_end|>', END_OF_TEXT = '<|endoftext|>';

// The Qwen3 template (models/templates/Qwen-Qwen3-0.6B.jinja in llama.cpp) for plain chats: an optional
// leading system message, then user and assistant turns. The reasoning (<think>...</think>) of earlier
// assistant turns is dropped, as the template does. Returns parts: { special: true } parts are control
// tokens, the rest is text that is tokenized without special-token parsing, so text a user types such as
// "<|im_start|>" stays text.
export function renderQwen3(messages, { thinking = true } = {}) {
  const parts = [];
  const sp = (t) => parts.push({ text: t, special: true });
  const tx = (t) => parts.push({ text: t, special: false });
  let start = 0;
  if (messages.length && messages[0].role === 'system') {
    sp(IM_START); tx('system\n' + messages[0].content); sp(IM_END); tx('\n');
    start = 1;
  }
  for (let i = start; i < messages.length; i++) {
    const m = messages[i];
    if (m.role === 'user' || m.role === 'system') {
      sp(IM_START); tx(m.role + '\n' + m.content); sp(IM_END); tx('\n');
    } else if (m.role === 'assistant') {
      let content = m.content;
      if (content.includes('</think>')) content = content.split('</think>').pop().replace(/^\n+/, '');
      sp(IM_START); tx('assistant\n' + content); sp(IM_END); tx('\n');
    } else {
      throw new Error(`unsupported role ${m.role}`);
    }
  }
  sp(IM_START); tx('assistant\n' + (thinking ? '' : '<think>\n\n</think>\n\n'));
  // merge neighbouring text parts
  const out = [];
  for (const p of parts) {
    if (!p.special && out.length && !out[out.length - 1].special) out[out.length - 1].text += p.text;
    else if (p.text) out.push({ ...p });
  }
  return out;
}

// Plain string form (what the parts spell), for tests and display.
export const partsText = (parts) => parts.map((p) => p.text).join('');

// Sampling. settings: { greedy, temperature, topK, topP }. Qwen3's recommended settings: thinking
// temperature 0.6, top-p 0.95, top-k 20; non-thinking 0.7, 0.8, 20. rand(): uniform in [0, 1).
export const QWEN3_SAMPLING = {
  thinking: { greedy: false, temperature: 0.6, topK: 20, topP: 0.95 },
  plain: { greedy: false, temperature: 0.7, topK: 20, topP: 0.8 },
};

export function argmax(logits) {
  let best = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
  return best;
}

export function sample(logits, s, rand = Math.random) {
  if (s.greedy || !(s.temperature > 0)) return argmax(logits);
  const k = Math.max(1, Math.min(s.topK || 20, logits.length));
  const ids = [], vals = [];                         // the k largest, kept in descending order
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i];
    if (ids.length === k && v <= vals[k - 1]) continue;
    let j = ids.length === k ? k - 1 : ids.length;
    if (ids.length < k) { ids.push(0); vals.push(0); }
    while (j > 0 && vals[j - 1] < v) { ids[j] = ids[j - 1]; vals[j] = vals[j - 1]; j--; }
    ids[j] = i; vals[j] = v;
  }
  const p = vals.map((v) => Math.exp((v - vals[0]) / s.temperature));
  const sum = p.reduce((a, b) => a + b, 0);
  let keep = k, cum = 0;
  for (let i = 0; i < k; i++) { cum += p[i] / sum; if (cum >= (s.topP ?? 1)) { keep = i + 1; break; } }
  const total = p.slice(0, keep).reduce((a, b) => a + b, 0);
  let r = rand() * total;
  for (let i = 0; i < keep; i++) { r -= p[i]; if (r < 0) return ids[i]; }
  return ids[keep - 1];
}

// Split generated text into its reasoning and its answer, for display.
export function splitThinking(text) {
  const open = text.indexOf('<think>');
  if (open < 0) return { thinking: '', answer: text, open: false };
  const close = text.indexOf('</think>', open);
  if (close < 0) return { thinking: text.slice(open + 7).replace(/^\n+/, ''), answer: '', open: true };
  return { thinking: text.slice(open + 7, close).trim(), answer: text.slice(close + 8).replace(/^\n+/, ''), open: false };
}
