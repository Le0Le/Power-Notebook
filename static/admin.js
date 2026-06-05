/**
 * Study Tool 後台監控儀表板 — 前端互動邏輯
 */

// ============================================================
// 全域狀態
// ============================================================
let currentPanel = 'chunks';
let currentChunks = [];
let gpuChart = null;
let vramChart = null;
let gpuHistory = [];
let systemPollInterval = null;
let logPollInterval = null;
let currentLogFilter = 'all';
let currentChunkFilter = 'all';

// ============================================================
// 工具函式
// ============================================================
function escapeHtml(str) {
  if (!str) return '';
  const d = document.createElement('div');
  d.textContent = str;
  return d.innerHTML;
}

function formatBytes(bytes) {
  if (!bytes || bytes === 0) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
}

function scoreColor(score) {
  if (score >= 0.8) return 'high';
  if (score >= 0.5) return 'mid';
  return 'low';
}

function scoreBarColor(score) {
  if (score >= 0.8) return 'var(--success)';
  if (score >= 0.5) return 'var(--warning)';
  return 'var(--error)';
}

// ============================================================
// 筆記本載入（填充所有 select）
// ============================================================
async function loadNotebooks() {
  try {
    const res = await fetch('/api/notebooks');
    const notebooks = await res.json();
    const selects = ['chunk-notebook-select', 'rag-notebook-select', 'log-notebook-select'];
    selects.forEach(id => {
      const el = document.getElementById(id);
      if (!el) return;
      
      if (id === 'rag-notebook-select') {
        el.innerHTML = '<option value="">選擇筆記本...</option>';
        el.innerHTML += '<option value="all">🔍 全局搜尋 (所有筆記本)</option>';
      } else {
        el.innerHTML = '<option value="">選擇筆記本...</option>';
      }
      
      notebooks.forEach(nb => {
        el.innerHTML += `<option value="${nb.id}">${escapeHtml(nb.title)} (${nb.vector_status || ''})</option>`;
      });
    });
  } catch (e) { console.error('載入筆記本失敗:', e); }
}

// ============================================================
// 面板切換
// ============================================================
function initTabSwitching() {
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const panel = btn.dataset.panel;
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`panel-${panel}`).classList.add('active');
      currentPanel = panel;
      // 進入系統面板時開始輪詢
      if (panel === 'system') { startSystemPoll(); }
      else { stopSystemPoll(); }
      // 進入日誌面板時開始輪詢
      if (panel === 'logs') { startLogPoll(); }
      else { stopLogPoll(); }
    });
  });
}

// ============================================================
// 面板 1：切片檢視
// ============================================================
function initChunkPanel() {
  const select = document.getElementById('chunk-notebook-select');
  const search = document.getElementById('chunk-search');

  select.addEventListener('change', () => {
    if (select.value) loadChunks(select.value);
  });
  search.addEventListener('input', () => renderChunks());

  // 篩選按鈕
  document.querySelectorAll('#panel-chunks .filter-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#panel-chunks .filter-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentChunkFilter = btn.dataset.filter;
      renderChunks();
    });
  });
}

async function loadChunks(notebookId) {
  const container = document.getElementById('chunks-container');
  container.innerHTML = '<div class="empty-state">載入中...</div>';
  try {
    const res = await fetch(`/api/notebooks/${notebookId}/chunks`);
    const data = await res.json();
    currentChunks = data.chunks || [];
    updateChunkStats();
    renderChunks();
  } catch (e) {
    container.innerHTML = '<div class="empty-state">載入切片資料失敗</div>';
  }
}

function updateChunkStats() {
  const total = currentChunks.length;
  const withImage = currentChunks.filter(c => c.chunk_type === 'image' || c.has_image).length;
  const withTable = currentChunks.filter(c => c.chunk_type === 'table').length;
  const textOnly = total - withImage - withTable;
  const avgChars = total > 0 ? Math.round(currentChunks.reduce((s, c) => s + c.char_count, 0) / total) : 0;
  document.getElementById('total-chunks').textContent = total;
  document.getElementById('text-chunks').textContent = textOnly;
  document.getElementById('table-chunks').textContent = withTable;
  document.getElementById('image-chunks').textContent = withImage;
  document.getElementById('avg-chars').textContent = avgChars;
}

function chunkTypeBadge(type) {
  const map = {
    'text': { label: '文字', cls: 'type-text' },
    'table': { label: '表格', cls: 'type-table' },
    'image': { label: '圖片', cls: 'type-image' },
    'heading': { label: '標題', cls: 'type-heading' },
  };
  const info = map[type] || { label: type, cls: 'type-text' };
  return `<span class="chunk-type-badge ${info.cls}">${info.label}</span>`;
}

function hierarchyBreadcrumb(hierarchy) {
  if (!hierarchy || hierarchy.length === 0) return '';
  const crumbs = hierarchy.map(h => `<span class="breadcrumb-item">${escapeHtml(h)}</span>`);
  return `<div class="chunk-hierarchy">${crumbs.join('<span class="breadcrumb-sep">›</span>')}</div>`;
}

function renderChunks() {
  const container = document.getElementById('chunks-container');
  const searchTerm = (document.getElementById('chunk-search').value || '').toLowerCase();
  let filtered = currentChunks;

  if (currentChunkFilter === 'text') filtered = filtered.filter(c => c.chunk_type === 'text');
  if (currentChunkFilter === 'table') filtered = filtered.filter(c => c.chunk_type === 'table');
  if (currentChunkFilter === 'image') filtered = filtered.filter(c => c.chunk_type === 'image' || c.has_image);
  if (searchTerm) filtered = filtered.filter(c => c.text.toLowerCase().includes(searchTerm));

  if (filtered.length === 0) {
    container.innerHTML = '<div class="empty-state">沒有符合條件的切片</div>';
    return;
  }

  container.innerHTML = filtered.map(c => `
    <div class="chunk-card chunk-type-${c.chunk_type || 'text'}" onclick="this.classList.toggle('expanded')">
      <div class="chunk-card-header">
        <span class="chunk-index">#${c.index}</span>
        <div class="chunk-badges">
          ${chunkTypeBadge(c.chunk_type || 'text')}
          <span class="chunk-badge">${c.char_count} 字元</span>
        </div>
      </div>
      ${hierarchyBreadcrumb(c.section_hierarchy)}
      <div class="chunk-text">${escapeHtml(c.text)}</div>
      ${c.has_image && c.image_base64 ? `<div class="chunk-image"><img src="data:image/${c.image_ext || 'png'};base64,${c.image_base64}" alt="切片圖片"></div>` : ''}
    </div>
  `).join('');
}

// ============================================================
// 面板 2：RAG 追蹤
// ============================================================
function initRagPanel() {
  document.getElementById('btn-rag-search').addEventListener('click', runRagSimulation);
  document.getElementById('rag-query').addEventListener('keydown', e => {
    if (e.key === 'Enter' && e.ctrlKey) runRagSimulation();
  });
}

async function runRagSimulation() {
  const notebookId = document.getElementById('rag-notebook-select').value;
  const query = document.getElementById('rag-query').value.trim();
  const model = document.getElementById('rag-model-select').value;
  const topK = parseInt(document.getElementById('rag-topk').value) || 5;
  const resultsDiv = document.getElementById('rag-results');
  const btn = document.getElementById('btn-rag-search');

  if (!notebookId || !query) {
    resultsDiv.innerHTML = '<div class="empty-state">請選擇筆記本並輸入查詢文字</div>';
    return;
  }

  btn.disabled = true;
  btn.textContent = '搜尋中...';
  resultsDiv.innerHTML = '<div class="rag-loading"><div class="spinner"></div><div>正在進行向量搜尋...</div></div>';

  try {
    const res = await fetch('/api/rag/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ notebook_id: notebookId, query, embedding_model: model, top_k: topK }),
    });
    const data = await res.json();

    if (data.error) {
      resultsDiv.innerHTML = `<div class="empty-state">❌ ${escapeHtml(data.error)}</div>`;
      return;
    }

    if (!data.results || data.results.length === 0) {
      resultsDiv.innerHTML = '<div class="empty-state">未找到相關切片</div>';
      return;
    }

    resultsDiv.innerHTML = data.results.map((r, i) => `
      <div class="result-card">
        <div class="result-header">
          <span class="result-rank">#${i + 1} · 筆記本【${escapeHtml(r.notebook_title)}】· 切片 ${r.chunk_index}</span>
          <span class="result-score ${scoreColor(r.score)}">${(r.score * 100).toFixed(1)}%</span>
        </div>
        <div class="score-bar-container">
          <div class="score-bar" style="width:${r.score * 100}%;background:${scoreBarColor(r.score)}"></div>
        </div>
        <div class="result-text">${escapeHtml(r.text)}</div>
        ${r.has_image ? '<div style="margin-top:8px;font-size:0.8rem;color:var(--warning)">🖼️ 此切片含有圖片</div>' : ''}
      </div>
    `).join('');
  } catch (e) {
    resultsDiv.innerHTML = `<div class="empty-state">❌ 搜尋失敗：${e.message}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = '🔍 搜尋';
  }
}

// ============================================================
// 面板 3：系統監控
// ============================================================
function initSystemCharts() {
  // GPU 使用率折線圖
  const gpuCtx = document.getElementById('chart-gpu-util');
  if (gpuCtx) {
    gpuChart = new Chart(gpuCtx, {
      type: 'line',
      data: {
        labels: Array(30).fill(''),
        datasets: [{
          data: Array(30).fill(0),
          borderColor: '#6366f1', backgroundColor: 'rgba(99,102,241,0.1)',
          fill: true, tension: 0.4, pointRadius: 0, borderWidth: 2,
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { display: false },
          y: { min: 0, max: 100, ticks: { color: '#64748b', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.05)' } }
        },
        animation: { duration: 300 },
      }
    });
  }

  // VRAM 甜甜圈圖
  const vramCtx = document.getElementById('chart-vram');
  if (vramCtx) {
    vramChart = new Chart(vramCtx, {
      type: 'doughnut',
      data: {
        labels: ['已使用', '剩餘'],
        datasets: [{
          data: [0, 100],
          backgroundColor: ['#6366f1', 'rgba(255,255,255,0.05)'],
          borderWidth: 0, cutout: '70%',
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        animation: { duration: 300 },
      }
    });
  }
}

async function pollSystemInfo() {
  try {
    const res = await fetch('/api/system/gpu');
    const data = await res.json();

    // GPU
    const gpuStatus = document.getElementById('gpu-status');
    if (data.gpu) {
      gpuStatus.className = 'status-dot online';
      document.getElementById('gpu-name').textContent = data.gpu.gpu_name || '';
      document.getElementById('gpu-util-value').textContent = data.gpu.gpu_utilization + '%';
      document.getElementById('vram-value').textContent = `${data.gpu.memory_used_mb} / ${data.gpu.memory_total_mb} MB`;
      document.getElementById('gpu-temp').textContent = data.gpu.temperature_c;
      document.getElementById('gpu-power').textContent = Math.round(data.gpu.power_draw_w);

      // 更新折線圖
      if (gpuChart) {
        gpuHistory.push(data.gpu.gpu_utilization);
        if (gpuHistory.length > 30) gpuHistory.shift();
        gpuChart.data.datasets[0].data = [...gpuHistory];
        gpuChart.data.labels = gpuHistory.map(() => '');
        gpuChart.update('none');
      }
      // 更新甜甜圈圖
      if (vramChart) {
        const used = data.gpu.memory_used_mb;
        const free = data.gpu.memory_total_mb - used;
        vramChart.data.datasets[0].data = [used, free > 0 ? free : 0];
        vramChart.update('none');
      }
    } else {
      gpuStatus.className = 'status-dot offline';
    }

    // CPU / RAM
    document.getElementById('cpu-value').textContent = data.cpu_percent + '%';
    document.getElementById('cpu-bar').style.width = data.cpu_percent + '%';
    document.getElementById('ram-value').textContent = `${data.ram_used_gb} / ${data.ram_total_gb} GB`;
    const ramPct = (data.ram_used_gb / data.ram_total_gb * 100).toFixed(0);
    document.getElementById('ram-bar').style.width = ramPct + '%';
  } catch (e) {
    console.error('系統監控輪詢失敗:', e);
  }
}

function startSystemPoll() {
  if (!gpuChart) initSystemCharts();
  pollSystemInfo();
  if (!systemPollInterval) systemPollInterval = setInterval(pollSystemInfo, 2000);
}

function stopSystemPoll() {
  if (systemPollInterval) { clearInterval(systemPollInterval); systemPollInterval = null; }
}

// ============================================================
// 面板 4：日誌
// ============================================================
function initLogPanel() {
  const select = document.getElementById('log-notebook-select');
  select.addEventListener('change', () => {
    if (select.value) loadLogs(select.value);
  });

  document.querySelectorAll('#panel-logs .filter-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#panel-logs .filter-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentLogFilter = btn.dataset.level;
      const nbId = document.getElementById('log-notebook-select').value;
      if (nbId) loadLogs(nbId);
    });
  });
}

async function loadLogs(notebookId) {
  const container = document.getElementById('log-container');
  try {
    const res = await fetch(`/api/logs/${notebookId}`);
    const entries = await res.json();
    let filtered = entries;
    if (currentLogFilter !== 'all') {
      filtered = entries.filter(e => e.level === currentLogFilter || e.level.startsWith(currentLogFilter));
    }

    if (filtered.length === 0) {
      container.innerHTML = '<div class="empty-state">沒有符合條件的日誌</div>';
      return;
    }

    container.innerHTML = filtered.map(e => `
      <div class="log-entry ${escapeHtml(e.level)}">
        <span class="log-timestamp">${escapeHtml(e.timestamp)}</span>
        <span class="log-level ${escapeHtml(e.level)}">${escapeHtml(e.level)}</span>
        <span class="log-message">${escapeHtml(e.message)}</span>
      </div>
    `).join('');
    container.scrollTop = container.scrollHeight;
  } catch (e) {
    container.innerHTML = '<div class="empty-state">載入日誌失敗</div>';
  }
}

function startLogPoll() {
  if (!logPollInterval) {
    logPollInterval = setInterval(() => {
      const nbId = document.getElementById('log-notebook-select').value;
      if (nbId) loadLogs(nbId);
    }, 5000);
  }
}

function stopLogPoll() {
  if (logPollInterval) { clearInterval(logPollInterval); logPollInterval = null; }
}

// ============================================================
// 面板 5：模型狀態
// ============================================================
async function loadSystemModels() {
  try {
    const res = await fetch('/api/system/models');
    const data = await res.json();
    const ollamaStatus = document.getElementById('ollama-status');

    if (data.status === 'online') {
      ollamaStatus.className = 'status-dot online';
    } else {
      ollamaStatus.className = 'status-dot offline';
    }

    // 已載入模型
    const loadedDiv = document.getElementById('loaded-models');
    if (data.loaded && data.loaded.length > 0) {
      loadedDiv.innerHTML = data.loaded.map(m => `
        <div class="model-card">
          <div class="model-card-name">${escapeHtml(m.name)}</div>
          <div class="model-card-detail">大小：${formatBytes(m.size)}</div>
          <div class="model-card-vram">VRAM：${formatBytes(m.size_vram)}</div>
        </div>
      `).join('');
    } else {
      loadedDiv.innerHTML = '<div class="empty-state">目前沒有載入到記憶體的模型</div>';
    }

    // 已安裝模型
    const installedDiv = document.getElementById('installed-models');
    if (data.installed && data.installed.length > 0) {
      installedDiv.innerHTML = data.installed.map(m => `
        <div class="model-card">
          <div class="model-card-name">${escapeHtml(m.name)}</div>
          <div class="model-card-detail">${m.parameter_size || ''} · ${m.quantization || ''} · ${formatBytes(m.size)}</div>
        </div>
      `).join('');
    } else {
      installedDiv.innerHTML = '<div class="empty-state">Ollama 離線或無已安裝模型</div>';
    }
  } catch (e) {
    console.error('載入模型狀態失敗:', e);
  }
}

async function loadModelStats() {
  try {
    const res = await fetch('/api/models/stats');
    const data = await res.json();
    const container = document.getElementById('model-stats-container');
    const allStats = [...(data.embedding || []), ...(data.llm || [])];

    if (allStats.length === 0) {
      container.innerHTML = '<div class="empty-state">尚無模型使用記錄</div>';
      return;
    }

    container.innerHTML = '<div class="model-stats-grid">' + allStats.map(s => `
      <div class="stats-card">
        <div class="stats-card-name">${escapeHtml(s.model_name)}</div>
        <div class="stats-card-tokens">累計消耗 ${s.total_tokens?.toLocaleString() || 0} Tokens</div>
        <div class="stats-card-notebooks">涉及 ${s.notebooks?.length || 0} 個筆記本</div>
      </div>
    `).join('') + '</div>';
  } catch (e) {
    console.error('載入模型統計失敗:', e);
  }
}

// ============================================================
// 初始化
// ============================================================
document.addEventListener('DOMContentLoaded', () => {
  loadNotebooks();
  initTabSwitching();
  initChunkPanel();
  initRagPanel();
  initLogPanel();
  loadSystemModels();
  loadModelStats();
  // 預設進入切片面板，不啟動系統輪詢
  pollSystemInfo(); // 先抓一次更新狀態指示燈
});
