'use strict';
/* Enterprise Document Intelligence — Frontend Application
 * Single-page app wired to the FastAPI backend at the same origin.
 * Pages: Dashboard | Extract | Library | Analytics
 */

const API = '';
let allDocs = [], docPage = 0;
const docsPerPage = 8;
let kwData = null;
let navBtns = null;

// ─── Navigation ─────────────────────────────────────────────────────────────
function showPage(name) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.getElementById('page-' + name).classList.add('active');
  navBtns = navBtns || document.querySelectorAll('.nav-btn');
  const pages = ['dashboard', 'extract', 'library', 'analytics'];
  navBtns.forEach((b, i) => b.classList.toggle('active', pages[i] === name));
  if (name === 'library')   loadDocuments();
  if (name === 'analytics') loadAnalytics();
  if (name === 'dashboard') loadDashboard();
}

// ─── Toast notifications ────────────────────────────────────────────────────
function toast(msg, type = 'info') {
  const icons = { info: 'ℹ️', success: '✅', error: '❌', warn: '⚠️' };
  const el = document.createElement('div');
  el.className = 'toast';
  el.innerHTML = `<span>${icons[type] || 'ℹ️'}</span><span>${msg}</span>`;
  document.getElementById('toasts').appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

// ─── Utility helpers ─────────────────────────────────────────────────────────
function fmtSize(bytes) {
  if (bytes < 1024)    return bytes + ' B';
  if (bytes < 1048576) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / 1048576).toFixed(2) + ' MB';
}
function fmtDate(str)  { return str ? new Date(str).toLocaleString() : '—'; }
function fmtMs(n)      { return n == null ? '—' : n >= 1000 ? (n / 1000).toFixed(1) + 's' : n + 'ms'; }

function setAlert(id, msg, type = 'error') {
  const el = document.getElementById(id);
  el.className = `alert alert-${type}`;
  el.textContent = msg;
  el.style.display = '';
}
function hideAlert(id) { document.getElementById(id).style.display = 'none'; }

function setBtn(id, loading, label) {
  const b = document.getElementById(id);
  b.disabled = loading;
  b.innerHTML = loading ? `<span class="spinner"></span> ${label}` : label;
}

function copyResult(preId) {
  const text = document.getElementById(preId).textContent;
  navigator.clipboard.writeText(text).then(() => toast('Copied!', 'success'));
}
function downloadResult(preId, filename) {
  const text = document.getElementById(preId).textContent;
  const a = Object.assign(document.createElement('a'), {
    href: URL.createObjectURL(new Blob([text], { type: 'text/plain' })),
    download: filename,
  });
  a.click();
}

// ─── Reading progress bar ────────────────────────────────────────────────────
document.addEventListener('scroll', () => {
  const max = document.body.scrollHeight - window.innerHeight;
  document.getElementById('readingBar').style.width = max > 0 ? (window.scrollY / max * 100) + '%' : '0';
});

// ─── Health check ─────────────────────────────────────────────────────────────
async function checkHealth() {
  try {
    const r = await fetch(`${API}/health`);
    const d = await r.json();
    document.getElementById('statusDot').className = 'status-dot ok';
    document.getElementById('healthBadge').className = 'badge badge-green';
    document.getElementById('healthBadge').textContent = '● Online';
    const feats = {
      'PDF Extraction': d.features?.pdf_extraction,
      'Anthropic AI':   d.features?.anthropic_ai,
      'AWS Bedrock':    d.features?.aws_bedrock,
      'Local Mode':     d.features?.local_mode,
      'Table Extraction':   d.features?.table_extraction,
      'Keyword Extraction': d.features?.keyword_extraction,
    };
    document.getElementById('featureGrid').innerHTML = Object.entries(feats).map(([k, v]) =>
      `<div style="display:flex;align-items:center;gap:0.4rem;font-size:0.8rem">
        <span class="badge ${v ? 'badge-green' : 'badge-red'}" style="font-size:0.65rem">${v ? 'ON' : 'OFF'}</span>
        <span style="color:${v ? 'var(--text)' : 'var(--muted)'}">${k}</span>
      </div>`
    ).join('');
    return d;
  } catch {
    document.getElementById('statusDot').className = 'status-dot';
    document.getElementById('healthBadge').className = 'badge badge-red';
    document.getElementById('healthBadge').textContent = '● Offline';
  }
}

// ─── Dashboard ───────────────────────────────────────────────────────────────
async function loadDashboard() {
  checkHealth();
  try {
    const r = await fetch(`${API}/stats`);
    const d = await r.json();
    animateNumber('statDocs',  d.total_documents || 0);
    animateNumber('statJobs',  d.total_jobs      || 0);
    animateNumber('statAPI',   d.total_requests  || 0);
    document.getElementById('statTime').textContent =
      d.avg_processing_ms ? Math.round(d.avg_processing_ms) + 'ms' : '—';
    const rawEl = document.getElementById('rawStats');
    if (rawEl) rawEl.textContent = JSON.stringify(d, null, 2);
    renderActivity(d.recent_jobs || []);
  } catch (e) { console.warn('stats error', e); }
}

function animateNumber(id, target) {
  const el = document.getElementById(id);
  let start = 0;
  const step = target / (600 / 16);
  const tick = () => {
    start = Math.min(start + step, target);
    el.textContent = Math.round(start).toLocaleString();
    if (start < target) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function renderActivity(jobs) {
  const feed = document.getElementById('activityFeed');
  if (!jobs.length) {
    feed.innerHTML = '<div style="color:var(--muted);font-size:0.82rem">No recent activity</div>';
    return;
  }
  feed.innerHTML = jobs.slice(0, 8).map(j => `
    <div class="timeline-item">
      <div class="timeline-dot ${j.status === 'failed' ? 'error' : ''}"></div>
      <div class="timeline-content">
        <div class="timeline-time">${fmtDate(j.created_at)}</div>
        <div class="timeline-text">${j.job_type || 'extraction'} — <strong>${j.filename || '—'}</strong>
          <span class="badge ${j.status === 'completed' ? 'badge-green' : j.status === 'failed' ? 'badge-red' : 'badge-warn'}"
                style="margin-left:0.3rem">${j.status}</span>
        </div>
      </div>
    </div>`).join('');
}

// ─── Quick extract (dashboard) ───────────────────────────────────────────────
function handleQuickFile() {
  const f = document.getElementById('quickFile').files[0];
  if (!f) return;
  document.getElementById('quickPreview').style.display = 'flex';
  document.getElementById('quickFname').textContent = f.name;
  document.getElementById('quickFsize').textContent = fmtSize(f.size);
  document.getElementById('quickResult').style.display = 'none';
}

async function runQuickExtract() {
  const f = document.getElementById('quickFile').files[0];
  if (!f) return;
  setBtn('quickBtn', true, 'Extracting…');
  try {
    const fd = new FormData();
    fd.append('file', f);
    const [textR, kwR] = await Promise.all([
      fetch(`${API}/extract/text`,     { method: 'POST', body: fd }),
      fetch(`${API}/extract/keywords`, { method: 'POST', body: new FormData(fd) }),
    ]);
    const text = await textR.json();
    const kw   = await kwR.json();
    document.getElementById('quickMeta').innerHTML = `
      <span class="badge badge-green">✓ ${text.page_count || 0} pages</span>
      <span class="badge badge-blue">${(text.word_count || 0).toLocaleString()} words</span>
      <span class="badge badge-cyan">${fmtMs(text.processing_time_ms)}</span>`;
    document.getElementById('quickText').textContent = text.text || '(empty)';
    renderKeywordCloud('quickKeywords', kw.keywords || []);
    document.getElementById('quickResult').style.display = '';
    toast('Quick extract complete!', 'success');
  } catch (e) { toast('Extraction failed: ' + e.message, 'error'); }
  finally     { setBtn('quickBtn', false, 'Extract Now'); }
}

function switchQuickTab(tab) {
  document.querySelectorAll('#quickResult .tab').forEach((t, i) =>
    t.classList.toggle('active', (tab === 'text') === (i === 0)));
  document.getElementById('qt-text').style.display     = tab === 'text'     ? '' : 'none';
  document.getElementById('qt-keywords').style.display = tab === 'keywords' ? '' : 'none';
}

// ─── Keyword cloud renderer ───────────────────────────────────────────────────
function renderKeywordCloud(containerId, keywords) {
  if (!keywords.length) {
    document.getElementById(containerId).innerHTML = '<div style="color:var(--muted)">No keywords found</div>';
    return;
  }
  const max = keywords[0].score || keywords[0].count || 1;
  document.getElementById(containerId).innerHTML = keywords.map(k => {
    const w   = (k.score || k.count || 0) / max;
    const cls = w > 0.6 ? 'kw-weight-high' : w > 0.3 ? 'kw-weight-mid' : 'kw-weight-low';
    return `<span class="keyword-pill ${cls}" style="font-size:${0.7 + w * 0.6}rem">${k.word || k.keyword}</span>`;
  }).join('');
}

// ─── Extract tab switching ────────────────────────────────────────────────────
const EXTRACT_TABS = ['text', 'structured', 'tables', 'keywords'];
function switchExtractTab(tab) {
  document.querySelectorAll('#page-extract > .tabs .tab').forEach((t, i) =>
    t.classList.toggle('active', EXTRACT_TABS[i] === tab));
  EXTRACT_TABS.forEach(t => {
    document.getElementById(`et-${t}`).style.display = t === tab ? '' : 'none';
  });
}

// ─── File select ─────────────────────────────────────────────────────────────
const PREFIX_INPUT = { text: 'textFile', struct: 'structFile', table: 'tableFile', kw: 'kwFile' };
function handleFileSelect(prefix) {
  const f = document.getElementById(PREFIX_INPUT[prefix]).files[0];
  if (!f) return;
  document.getElementById(prefix + 'Preview').style.display = 'flex';
  document.getElementById(prefix + 'Fname').textContent = f.name;
  document.getElementById(prefix + 'Fsize').textContent = fmtSize(f.size);
  document.getElementById(prefix + 'Btn').disabled = false;
  const resEl = document.getElementById(prefix + 'Result');
  if (resEl) resEl.style.display = 'none';
  const altEl = document.getElementById(prefix + 'Alert');
  if (altEl) hideAlert(prefix + 'Alert');
}

// ─── Drag and drop (global setup) ────────────────────────────────────────────
['quickZone', 'textZone', 'structZone', 'tableZone', 'kwZone'].forEach(id => {
  const zone = document.getElementById(id);
  if (!zone) return;
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag'); });
  zone.addEventListener('dragleave', ()  => zone.classList.remove('drag'));
  zone.addEventListener('drop', e => {
    e.preventDefault(); zone.classList.remove('drag');
    const input = zone.querySelector('input[type=file]');
    const dt = new DataTransfer(); dt.items.add(e.dataTransfer.files[0]);
    input.files = dt.files; input.dispatchEvent(new Event('change'));
  });
});

// ─── Text extraction ──────────────────────────────────────────────────────────
async function extractText() {
  const file = document.getElementById('textFile').files[0]; if (!file) return;
  setBtn('textBtn', true, 'Extracting…'); hideAlert('textAlert');
  animateProgress('textProgress', 'textProgressFill');
  try {
    const fd = new FormData(); fd.append('file', file);
    const r = await fetch(`${API}/extract/text`, { method: 'POST', body: fd });
    if (!r.ok) { const e = await r.json(); throw new Error(e.detail || r.statusText); }
    const d = await r.json();
    document.getElementById('textMeta').innerHTML = `
      <span class="badge badge-green">✓ ${d.page_count} pages</span>
      <span class="badge badge-blue">${(d.word_count || 0).toLocaleString()} words</span>
      <span class="badge badge-cyan">${fmtMs(d.processing_time_ms)}</span>
      <span style="color:var(--muted);font-size:0.78rem">${d.filename}</span>`;
    document.getElementById('textOutput').textContent = d.text || '(No text extracted)';
    document.getElementById('textResult').style.display = '';
    toast('Text extracted successfully', 'success');
  } catch (e) { setAlert('textAlert', e.message); toast(e.message, 'error'); }
  finally     { setBtn('textBtn', false, 'Extract Text'); stopProgress('textProgress'); }
}

// ─── Structured extraction ────────────────────────────────────────────────────
async function extractStructured() {
  const file = document.getElementById('structFile').files[0]; if (!file) return;
  setBtn('structBtn', true, 'Extracting…'); hideAlert('structAlert');
  try {
    const fd = new FormData(); fd.append('file', file);
    fd.append('mode', document.getElementById('modeSelect').value);
    const p = document.getElementById('customPrompt').value.trim();
    if (p) fd.append('custom_prompt', p);
    const r = await fetch(`${API}/extract/structured`, { method: 'POST', body: fd });
    if (!r.ok) { const e = await r.json(); throw new Error(e.detail || r.statusText); }
    const d = await r.json();
    document.getElementById('structMeta').innerHTML = `
      <span class="badge badge-green">✓ Extracted</span>
      <span class="badge badge-blue">${d.model_used || 'local'}</span>
      <span class="badge badge-cyan">${fmtMs(d.processing_time_ms)}</span>`;
    document.getElementById('structOutput').textContent = JSON.stringify(d.extracted_data, null, 2);
    document.getElementById('structResult').style.display = '';
    toast('Structured data extracted!', 'success');
  } catch (e) { setAlert('structAlert', e.message); toast(e.message, 'error'); }
  finally     { setBtn('structBtn', false, 'Extract Structured Data'); }
}

// ─── Table extraction ─────────────────────────────────────────────────────────
async function extractTables() {
  const file = document.getElementById('tableFile').files[0]; if (!file) return;
  setBtn('tableBtn', true, 'Extracting…'); hideAlert('tableAlert');
  const fmt = document.getElementById('tableFormat').value;
  try {
    const fd = new FormData(); fd.append('file', file); fd.append('output_format', fmt);
    const r = await fetch(`${API}/extract/tables`, { method: 'POST', body: fd });
    if (!r.ok) { const e = await r.json(); throw new Error(e.detail || r.statusText); }
    const d = await r.json();
    document.getElementById('tableMeta').innerHTML = `
      <span class="badge badge-green">✓ ${d.table_count} table${d.table_count !== 1 ? 's' : ''}</span>
      <span class="badge badge-cyan">${fmtMs(d.processing_time_ms)}</span>`;
    renderTables(d.tables || [], fmt);
    document.getElementById('tableResult').style.display = '';
    toast(`${d.table_count} table(s) extracted`, 'success');
  } catch (e) { setAlert('tableAlert', e.message); toast(e.message, 'error'); }
  finally     { setBtn('tableBtn', false, 'Extract Tables'); }
}

function renderTables(tables, fmt) {
  if (!tables.length) {
    document.getElementById('tableContent').innerHTML =
      '<div style="color:var(--muted);padding:1rem">No tables found in document</div>';
    return;
  }
  document.getElementById('tableContent').innerHTML = tables.map((t, i) => {
    if (fmt === 'markdown') {
      return `<div class="result-box" style="margin-bottom:0.75rem">
        <strong style="font-size:0.8rem;color:var(--muted)">Table ${i + 1} (page ${t.page})</strong>
        <pre style="margin-top:0.5rem">${t.markdown || ''}</pre></div>`;
    }
    const headers = t.headers || [];
    const rows    = t.rows    || [];
    return `<div style="margin-bottom:1rem">
      <div class="meta-row">
        <span class="badge badge-blue">Table ${i + 1}</span>
        <span style="font-size:0.75rem;color:var(--muted)">
          Page ${t.page} · ${rows.length} rows × ${headers.length || (rows[0] || []).length} cols
        </span>
      </div>
      <div class="table-wrap"><table>
        ${headers.length ? `<thead><tr>${headers.map(h => `<th>${h}</th>`).join('')}</tr></thead>` : ''}
        <tbody>
          ${rows.slice(0, 20).map(row =>
            `<tr>${(Array.isArray(row) ? row : Object.values(row)).map(c => `<td>${c ?? ''}</td>`).join('')}</tr>`
          ).join('')}
          ${rows.length > 20 ? `<tr><td colspan="${headers.length || 1}" style="color:var(--muted);text-align:center">…${rows.length - 20} more rows</td></tr>` : ''}
        </tbody>
      </table></div></div>`;
  }).join('');
}

// ─── Keyword extraction ───────────────────────────────────────────────────────
async function extractKeywords() {
  const file = document.getElementById('kwFile').files[0]; if (!file) return;
  setBtn('kwBtn', true, 'Extracting…'); hideAlert('kwAlert');
  const topN = document.getElementById('kwTopN').value || 20;
  try {
    const fd = new FormData(); fd.append('file', file); fd.append('top_n', topN);
    const r = await fetch(`${API}/extract/keywords`, { method: 'POST', body: fd });
    if (!r.ok) { const e = await r.json(); throw new Error(e.detail || r.statusText); }
    kwData = await r.json();
    document.getElementById('kwMeta').innerHTML = `
      <span class="badge badge-green">✓ ${kwData.keywords?.length || 0} keywords</span>
      <span class="badge badge-cyan">${fmtMs(kwData.processing_time_ms)}</span>`;
    renderKeywordCloud('kwCloud', kwData.keywords || []);
    renderKwChart(kwData.keywords || []);
    renderEntities(kwData.entities || {});
    renderTextStats(kwData.text_stats || {});
    document.getElementById('kwResult').style.display = '';
    toast('Keywords extracted!', 'success');
  } catch (e) { setAlert('kwAlert', e.message); toast(e.message, 'error'); }
  finally     { setBtn('kwBtn', false, 'Extract Keywords & Entities'); }
}

function renderKwChart(keywords) {
  const max = keywords[0]?.score || keywords[0]?.count || 1;
  document.getElementById('kw-chart').innerHTML =
    '<div id="kwBarChart" style="margin-top:0.5rem">' +
    keywords.slice(0, 15).map(k => {
      const v   = k.score || k.count || 0;
      const pct = Math.round(v / max * 100);
      return `<div class="chart-bar">
        <span class="chart-label">${k.word || k.keyword}</span>
        <div class="chart-track"><div class="chart-fill" style="width:${pct}%"></div></div>
        <span class="chart-count">${typeof v === 'number' && v < 1 ? v.toFixed(3) : v}</span>
      </div>`;
    }).join('') + '</div>';
}

function renderEntities(entities) {
  const categories = {
    emails: '📧', urls: '🔗', dates: '📅', money: '💰',
    phones: '📞', proper_nouns: '🏷️',
  };
  document.getElementById('kw-entities').innerHTML =
    Object.entries(categories).map(([cat, icon]) => {
      const items = entities[cat] || [];
      if (!items.length) return '';
      return `<div style="margin-bottom:1rem">
        <div style="font-size:0.78rem;color:var(--muted);margin-bottom:0.4rem">
          ${icon} ${cat.replace('_', ' ').toUpperCase()} (${items.length})</div>
        <div style="display:flex;flex-wrap:wrap;gap:0.3rem">
          ${items.slice(0, 20).map(e =>
            `<span class="badge badge-blue" style="font-size:0.72rem">${e}</span>`
          ).join('')}
        </div></div>`;
    }).join('') || '<div style="color:var(--muted)">No entities found</div>';
}

function renderTextStats(stats) {
  const fields = [
    ['Words',           (stats.word_count       || 0).toLocaleString()],
    ['Sentences',       (stats.sentence_count   || 0).toLocaleString()],
    ['Paragraphs',      (stats.paragraph_count  || 0).toLocaleString()],
    ['Unique Words',    (stats.unique_word_count || 0).toLocaleString()],
    ['Avg Word Length', stats.avg_word_length?.toFixed(1)       || '—'],
    ['Reading Ease',    stats.flesch_reading_ease?.toFixed(1)   || '—'],
    ['Grade Level',     stats.flesch_kincaid_grade?.toFixed(1)  || '—'],
    ['Vocab Richness',  stats.vocabulary_richness?.toFixed(3)   || '—'],
  ];
  document.getElementById('kw-stats').innerHTML =
    `<div class="grid2" style="margin-top:0.5rem">
      ${fields.map(([l, v]) =>
        `<div class="stat-card">
          <div class="stat-label">${l}</div>
          <div class="stat-value" style="font-size:1.3rem">${v}</div>
        </div>`
      ).join('')}
    </div>`;
}

function switchKwTab(tab) {
  const tabs = ['cloud', 'chart', 'entities', 'stats'];
  tabs.forEach((t, i) => {
    document.querySelectorAll('#kwResult .tab')[i]?.classList.toggle('active', t === tab);
    document.getElementById('kw-' + t).style.display = t === tab ? '' : 'none';
  });
}

// ─── Library ──────────────────────────────────────────────────────────────────
async function loadDocuments() {
  document.getElementById('docList').innerHTML =
    '<div style="color:var(--muted);padding:1rem">Loading…</div>';
  try {
    const r = await fetch(`${API}/documents?skip=0&limit=200`);
    const d = await r.json();
    allDocs = d.items || d || [];
    document.getElementById('docCount').textContent = allDocs.length + ' documents';
    filterDocs();
  } catch (e) {
    document.getElementById('docList').innerHTML =
      `<div class="alert alert-error">Failed to load documents: ${e.message}</div>`;
  }
}

function filterDocs() {
  const q      = document.getElementById('docSearch').value.toLowerCase();
  const status = document.getElementById('docStatusFilter').value;
  const filtered = allDocs.filter(d =>
    d.filename.toLowerCase().includes(q) && (!status || d.status === status));
  renderDocList(filtered, 0);
}

function renderDocList(docs, page) {
  docPage = page;
  const start     = page * docsPerPage;
  const pageItems = docs.slice(start, start + docsPerPage);
  if (!pageItems.length) {
    document.getElementById('docList').innerHTML =
      `<div class="empty-state"><span class="empty-icon">📂</span>No documents found</div>`;
    document.getElementById('docPagination').innerHTML = '';
    return;
  }
  document.getElementById('docList').innerHTML = pageItems.map(d => `
    <div class="doc-list-item" onclick="viewDoc('${d.document_id || d.id}')">
      <span class="doc-icon">📄</span>
      <div class="doc-info">
        <div class="doc-name">${d.filename}</div>
        <div class="doc-meta">${fmtDate(d.created_at)} · ${d.page_count || '?'} pages</div>
      </div>
      <span class="badge ${d.status === 'completed' ? 'badge-green' : d.status === 'failed' ? 'badge-red' : 'badge-warn'}">${d.status}</span>
      <div class="doc-actions">
        <button class="btn btn-sm btn-outline" onclick="event.stopPropagation();deleteDoc('${d.document_id || d.id}','${d.filename}')">🗑</button>
      </div>
    </div>`).join('');
  const totalPages = Math.ceil(docs.length / docsPerPage);
  document.getElementById('docPagination').innerHTML = Array.from({ length: totalPages }, (_, i) =>
    `<button class="btn btn-sm ${i === page ? '' : 'btn-outline'}" onclick="filterDocsPage(${i})">${i + 1}</button>`
  ).join('');
}

function filterDocsPage(page) {
  const q      = document.getElementById('docSearch').value.toLowerCase();
  const status = document.getElementById('docStatusFilter').value;
  const filtered = allDocs.filter(d =>
    d.filename.toLowerCase().includes(q) && (!status || d.status === status));
  renderDocList(filtered, page);
}

async function viewDoc(id) {
  document.getElementById('docDetailCard').style.display = '';
  document.getElementById('docDetail').innerHTML = '<div style="color:var(--muted)">Loading…</div>';
  try {
    const r = await fetch(`${API}/documents/${id}`);
    const d = await r.json();
    document.getElementById('docDetail').innerHTML = `
      <div class="grid2" style="margin-bottom:1rem">
        <div><div class="stat-label">Filename</div><div style="font-weight:600">${d.filename}</div></div>
        <div><div class="stat-label">Status</div><span class="badge ${d.status === 'completed' ? 'badge-green' : 'badge-warn'}">${d.status}</span></div>
        <div><div class="stat-label">Pages</div><div>${d.page_count || '—'}</div></div>
        <div><div class="stat-label">Created</div><div style="font-size:0.82rem">${fmtDate(d.created_at)}</div></div>
      </div>
      <div class="result-box"><pre>${JSON.stringify(d, null, 2)}</pre></div>`;
    document.getElementById('docDetailCard').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } catch (e) {
    document.getElementById('docDetail').innerHTML = `<div class="alert alert-error">${e.message}</div>`;
  }
}

function closeDocDetail() { document.getElementById('docDetailCard').style.display = 'none'; }

async function deleteDoc(id, name) {
  if (!confirm(`Delete "${name}"?`)) return;
  try {
    const r = await fetch(`${API}/documents/${id}`, { method: 'DELETE' });
    if (!r.ok) throw new Error('Delete failed');
    toast(`"${name}" deleted`, 'success');
    allDocs = allDocs.filter(d => (d.document_id || d.id) !== id);
    filterDocs();
  } catch (e) { toast('Delete failed: ' + e.message, 'error'); }
}

// ─── Analytics ────────────────────────────────────────────────────────────────
async function loadAnalytics() {
  try {
    const r = await fetch(`${API}/stats`);
    const d = await r.json();
    const rawEl = document.getElementById('rawStats');
    if (rawEl) rawEl.textContent = JSON.stringify(d, null, 2);
    renderBarChart('jobTypeChart',  d.job_types || { text_extraction: d.total_jobs || 0 });
    renderBarChart('endpointChart', d.endpoints || { '/extract/text': 0, '/extract/structured': 0 });
    renderTimelineChart(d.jobs_timeline || []);
  } catch (e) {
    const rawEl = document.getElementById('rawStats');
    if (rawEl) rawEl.textContent = 'Error: ' + e.message;
  }
}

function renderBarChart(containerId, data) {
  const entries = Object.entries(data).sort((a, b) => b[1] - a[1]);
  const max = entries[0]?.[1] || 1;
  document.getElementById(containerId).innerHTML =
    entries.map(([label, val]) => `
      <div class="chart-bar">
        <span class="chart-label">${label}</span>
        <div class="chart-track"><div class="chart-fill" style="width:${Math.round(val / max * 100)}%"></div></div>
        <span class="chart-count">${val}</span>
      </div>`).join('') || '<div style="color:var(--muted);font-size:0.82rem">No data</div>';
}

function renderTimelineChart(timeline) {
  const canvas = document.getElementById('timelineChart');
  if (!canvas || !timeline.length) return;
  const ctx = canvas.getContext('2d');
  canvas.width  = canvas.offsetWidth;
  canvas.height = 80;
  const max = Math.max(...timeline.map(t => t.count || 0), 1);
  const W = canvas.width, H = canvas.height, N = timeline.length;
  ctx.clearRect(0, 0, W, H);
  const grad = ctx.createLinearGradient(0, 0, W, 0);
  grad.addColorStop(0, '#6366f1'); grad.addColorStop(1, '#22d3ee');
  ctx.strokeStyle = grad; ctx.lineWidth = 2;
  ctx.beginPath();
  timeline.forEach((t, i) => {
    const x = (i / (N - 1 || 1)) * W;
    const y = H - (t.count / max) * (H - 10) - 5;
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  });
  ctx.stroke();
}

// ─── Progress animation ────────────────────────────────────────────────────────
function animateProgress(barId, fillId) {
  const bar  = document.getElementById(barId);
  const fill = document.getElementById(fillId);
  bar.style.display = ''; fill.style.width = '0%';
  let pct = 0;
  bar._timer = setInterval(() => { pct = Math.min(pct + 2, 90); fill.style.width = pct + '%'; }, 80);
}
function stopProgress(barId) {
  const bar = document.getElementById(barId);
  clearInterval(bar._timer); bar.style.display = 'none';
}

// ─── Boot ──────────────────────────────────────────────────────────────────────
loadDashboard();
setInterval(checkHealth, 30_000);
