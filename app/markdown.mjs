// markdown.mjs - renders the Markdown that models write (fenced code, headings, lists, tables, quotes,
// emphasis, inline code, links) as DOM nodes. The model's text is never parsed as HTML: parseMarkdown
// gives plain objects, and toDom builds elements and text nodes from them, so nothing in an answer can
// inject markup or script. Links are kept only for http and https URLs, and open in a new tab without a
// referrer. An unterminated code fence (while an answer streams) renders as an open code block.

// ---- blocks
const FENCE = /^ {0,3}(`{3,}|~{3,})\s*([\w+#.-]*)\s*$/;
const HEADING = /^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const RULE = /^ {0,3}([-*_])(\s*\1){2,}\s*$/;
const QUOTE = /^ {0,3}>\s?(.*)$/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const TABLE_SEP = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

const cells = (line) => {
  let s = line.trim();
  if (s.startsWith('|')) s = s.slice(1);
  if (s.endsWith('|') && !s.endsWith('\\|')) s = s.slice(0, -1);
  return s.split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, '|'));
};

export function parseMarkdown(text) {
  const lines = String(text).replace(/\r\n?/g, '\n').split('\n');
  const blocks = [];
  let i = 0;
  const isBlank = (l) => !l || !l.trim();
  const startsBlock = (l, next) => FENCE.test(l) || HEADING.test(l) || RULE.test(l) || QUOTE.test(l) || ITEM.test(l) ||
    (l.includes('|') && next !== undefined && TABLE_SEP.test(next) && next.includes('-'));
  while (i < lines.length) {
    const line = lines[i];
    if (isBlank(line)) { i++; continue; }
    let m;
    if ((m = FENCE.exec(line))) {
      const close = new RegExp(`^ {0,3}${m[1][0] === '`' ? '`' : '~'}{${m[1].length},}\\s*$`);
      const body = [];
      i++;
      while (i < lines.length && !close.test(lines[i])) body.push(lines[i++]);
      const open = i >= lines.length;
      i++;
      blocks.push({ type: 'code', lang: m[2] || '', text: body.join('\n'), open });
    } else if ((m = HEADING.exec(line))) {
      blocks.push({ type: 'heading', level: m[1].length, inline: parseInline(m[2]) });
      i++;
    } else if (RULE.test(line)) {
      blocks.push({ type: 'rule' });
      i++;
    } else if (QUOTE.test(line)) {
      const body = [];
      while (i < lines.length && (m = QUOTE.exec(lines[i]))) { body.push(m[1]); i++; }
      blocks.push({ type: 'quote', blocks: parseMarkdown(body.join('\n')) });
    } else if (line.includes('|') && i + 1 < lines.length && TABLE_SEP.test(lines[i + 1]) && lines[i + 1].includes('-')) {
      const head = cells(line), align = cells(lines[i + 1]).map((c) => (c.endsWith(':') ? (c.startsWith(':') ? 'center' : 'right') : 'left'));
      const rows = [];
      i += 2;
      while (i < lines.length && !isBlank(lines[i]) && lines[i].includes('|')) rows.push(cells(lines[i++]));
      blocks.push({ type: 'table', align, head: head.map(parseInline), rows: rows.map((r) => head.map((_, k) => parseInline(r[k] ?? ''))) });
    } else if ((m = ITEM.exec(line))) {
      const ordered = /\d/.test(m[2]);
      const base = m[1].length;
      const items = [];
      while (i < lines.length) {
        const l = lines[i];
        const im = ITEM.exec(l);
        if (im && im[1].length <= base + 1 && /\d/.test(im[2]) === ordered) { items.push([im[3]]); i++; continue; }
        if (im && im[1].length <= base + 1) break;          // a list of the other kind starts
        if (isBlank(l)) {                       // a blank line ends the list unless an item follows
          const n = lines[i + 1];
          const nm = n !== undefined && ITEM.exec(n);
          if (nm && nm[1].length <= base + 1 && /\d/.test(nm[2]) === ordered) { i++; continue; }
          if (n !== undefined && /^\s{2,}\S/.test(n) && items.length) { items[items.length - 1].push(''); i++; continue; }
          break;
        }
        if (im || /^\s+\S/.test(l) || !startsBlock(l, lines[i + 1])) {   // nested item or continuation
          if (!items.length) break;
          items[items.length - 1].push(im ? l.slice(base) : l.trim()); i++; continue;
        }
        break;
      }
      const start = ordered ? parseInt(m[2], 10) : 1;
      blocks.push({ type: 'list', ordered, start, items: items.map((it) => {
        const [first, ...rest] = it;
        const sub = rest.join('\n').replace(/^\n+/, '');
        const dedented = sub.split('\n').map((s) => s.replace(/^ {1,4}/, '')).join('\n');
        return { inline: parseInline(first), blocks: dedented.trim() ? parseMarkdown(dedented) : [] };
      }) });
    } else {
      const body = [];
      while (i < lines.length && !isBlank(lines[i]) && !(body.length && startsBlock(lines[i], lines[i + 1]))) body.push(lines[i++]);
      blocks.push({ type: 'para', inline: parseInline(body.join('\n')) });
    }
  }
  return blocks;
}

// ---- inline: code spans first (their content is literal), then links, then emphasis
export function parseInline(text) {
  const out = [];
  const s = String(text);
  let i = 0, buf = '';
  const flush = () => { if (buf) { for (const n of emphasis(buf)) out.push(n); buf = ''; } };
  while (i < s.length) {
    if (s[i] === '\\' && i + 1 < s.length && /[\\`*_{}[\]()#+\-.!|~>]/.test(s[i + 1])) { buf += '\u0000' + s[i + 1]; i += 2; continue; }
    if (s[i] === '`') {
      let n = 1;
      while (s[i + n] === '`') n++;
      const end = s.indexOf('`'.repeat(n), i + n);
      if (end > 0 && s[end + n] !== '`') {
        flush();
        let code = s.slice(i + n, end);
        if (/^ .* $/.test(code)) code = code.slice(1, -1);
        out.push({ t: 'code', v: code });
        i = end + n;
        continue;
      }
      buf += '`'.repeat(n); i += n; continue;
    }
    if (s[i] === '[') {
      const m = /^\[([^\]\n]{1,500})\]\((\S{1,2000}?)(?:\s+"[^"]*")?\)/.exec(s.slice(i));
      if (m) {
        flush();
        out.push({ t: 'a', href: /^https?:\/\//i.test(m[2]) ? m[2] : null, c: emphasis(m[1]), raw: m[2] });
        i += m[0].length;
        continue;
      }
    }
    const auto = /^https?:\/\/[^\s<>()]+[^\s<>().,;:!?'"]/.exec(s.slice(i));
    if (auto && (i === 0 || /[\s(]/.test(s[i - 1]))) { flush(); out.push({ t: 'a', href: auto[0], c: [{ t: 'text', v: auto[0] }] }); i += auto[0].length; continue; }
    buf += s[i++];
  }
  flush();
  return out;
}

const EMPH = [
  ['**', 'b'], ['__', 'b'], ['~~', 's'], ['*', 'i'], ['_', 'i'],
];
// the next occurrence of mark at or after from that is not an escaped character
function findMark(text, mark, from) {
  for (let k = text.indexOf(mark, from); k >= 0; k = text.indexOf(mark, k + 1)) if (text[k - 1] !== '\u0000') return k;
  return -1;
}
function emphasis(text) {
  for (const [mark, t] of EMPH) {
    let from = 0;
    for (;;) {
      const a = findMark(text, mark, from);
      if (a < 0) break;
      const b = findMark(text, mark, a + mark.length);
      if (b < 0) break;
      const inner = text.slice(a + mark.length, b);
      const okEdges = inner && !/^\s/.test(inner) && !/\s$/.test(inner);
      // _ inside words (snake_case) is not emphasis
      const wordy = mark[0] === '_' && (/\w/.test(text[a - 1] || '') || /\w/.test(text[b + mark.length] || ''));
      if (okEdges && !wordy && (mark.length === 2 || !inner.startsWith(mark))) {
        return [...emphasis(text.slice(0, a)), { t, c: emphasis(inner) }, ...emphasis(text.slice(b + mark.length))];
      }
      from = a + mark.length;
    }
  }
  return text ? [{ t: 'text', v: text.replace(/\u0000/g, '') }] : [];
}

// ---- DOM
function inlineDom(doc, parent, nodes) {
  for (const n of nodes) {
    if (n.t === 'text') {
      const parts = n.v.split('\n');
      parts.forEach((p, k) => { if (k) parent.append(doc.createElement('br')); if (p) parent.append(doc.createTextNode(p)); });
    } else if (n.t === 'code') {
      const c = doc.createElement('code'); c.textContent = n.v; parent.append(c);
    } else if (n.t === 'a') {
      if (n.href) {
        const a = doc.createElement('a');
        a.href = n.href; a.target = '_blank'; a.rel = 'noopener noreferrer';
        inlineDom(doc, a, n.c); parent.append(a);
      } else {
        inlineDom(doc, parent, n.c);
      }
    } else {
      const e = doc.createElement({ b: 'strong', i: 'em', s: 'del' }[n.t]);
      inlineDom(doc, e, n.c); parent.append(e);
    }
  }
}

// opts.onCopy(text, button): called by the copy button of each code block
export function toDom(doc, blocks, opts = {}) {
  const frag = doc.createDocumentFragment();
  for (const b of blocks) {
    let e;
    if (b.type === 'para') { e = doc.createElement('p'); inlineDom(doc, e, b.inline); }
    else if (b.type === 'heading') { e = doc.createElement(`h${Math.min(6, b.level + 2)}`); inlineDom(doc, e, b.inline); }
    else if (b.type === 'rule') e = doc.createElement('hr');
    else if (b.type === 'quote') { e = doc.createElement('blockquote'); e.append(toDom(doc, b.blocks, opts)); }
    else if (b.type === 'list') {
      e = doc.createElement(b.ordered ? 'ol' : 'ul');
      if (b.ordered && b.start !== 1) e.start = b.start;
      for (const it of b.items) {
        const li = doc.createElement('li');
        inlineDom(doc, li, it.inline);
        li.append(toDom(doc, it.blocks, opts));
        e.append(li);
      }
    } else if (b.type === 'table') {
      e = doc.createElement('div'); e.className = 'table';
      const t = doc.createElement('table'), th = doc.createElement('thead'), tb = doc.createElement('tbody');
      const row = (cs, tag, parent) => {
        const tr = doc.createElement('tr');
        cs.forEach((c, k) => { const td = doc.createElement(tag); td.style.textAlign = b.align[k] || 'left'; inlineDom(doc, td, c); tr.append(td); });
        parent.append(tr);
      };
      row(b.head, 'th', th);
      for (const r of b.rows) row(r, 'td', tb);
      t.append(th, tb); e.append(t);
    } else if (b.type === 'code') {
      e = doc.createElement('div'); e.className = 'codeblock';
      const bar = doc.createElement('div'); bar.className = 'codebar';
      const lang = doc.createElement('span'); lang.textContent = b.lang || 'text';
      const copy = doc.createElement('button'); copy.type = 'button'; copy.className = 'copy'; copy.textContent = 'Copy';
      copy.onclick = () => opts.onCopy && opts.onCopy(b.text, copy);
      bar.append(lang, copy);
      const pre = doc.createElement('pre'), code = doc.createElement('code');
      code.textContent = b.text; pre.append(code);
      e.append(bar, pre);
    }
    frag.append(e);
  }
  return frag;
}
