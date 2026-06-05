/**
 * NotebookLM — 前端應用邏輯
 * 單頁應用 (SPA)，處理路由、API 呼叫、SSE 串流、聊天等功能
 */

// ============================================================
// 全域狀態
// ============================================================

/** @type {'warehouse' | 'models' | 'notebook'} 目前頁面 */
let currentPage = 'warehouse';
let statusPollInterval = null;

/** @type {string|null} 目前開啟的筆記本 ID */
let currentNotebookId = null;

/** @type {Object|null} 目前筆記本資料 */
let currentNotebook = null;

/** @type {Object.<string, Chart>} Chart.js 圖表實例快取 */
const chartInstances = {};

// ============================================================
// DOM 元素參照
// ============================================================

const $app               = document.getElementById('app');
const $sidebar           = document.getElementById('sidebar');
const $mainContent       = document.getElementById('main-content');
const $btnNew            = document.getElementById('btn-new');
const $modalOverlay      = document.getElementById('modal-overlay');
const $btnModalClose     = document.getElementById('btn-modal-close');
const $formNew           = document.getElementById('form-new');
const $inputTitle        = document.getElementById('input-title');
const $inputFiles        = document.getElementById('input-files');
const $selectEmbedding   = document.getElementById('select-embedding');
const $selectLlm         = document.getElementById('select-llm');
const $btnSubmit         = document.getElementById('btn-submit');
const $btnSubmitText     = document.getElementById('btn-submit-text');
const $btnSubmitSpinner  = document.getElementById('btn-submit-spinner');
const $fileDropZone      = document.getElementById('file-drop-zone');
const $fileList          = document.getElementById('file-list');
const $notebookList      = document.getElementById('notebook-list');
const $notebookEmpty     = document.getElementById('notebook-empty');
const $btnBack           = document.getElementById('btn-back');
const $notebookTitle     = document.getElementById('notebook-title');
const $notebookTabs      = document.getElementById('notebook-tabs');
const $tabOriginal       = document.getElementById('tab-original');
const $tabSummary        = document.getElementById('tab-summary');
const $tabDetails        = document.getElementById('tab-details');
const $tabParsed         = document.getElementById('tab-parsed');
const $chatMessages      = document.getElementById('chat-messages');
const $chatInput         = document.getElementById('chat-input');
const $chatModelSelect   = document.getElementById('chat-model-select');
const $chatRerankCheckbox = document.getElementById('chat-rerank-checkbox');
const $btnSend           = document.getElementById('btn-send');

// ============================================================
// 動態載入模型
// ============================================================

/** 儲存動態獲取的可用模型 */
let availableModels = { llm: [], embedding: [] };

/**
 * 從後端 API 動態載入可用模型列表並填充下拉選單
 */
async function loadAvailableModels() {
  try {
    const res = await fetch('/api/models');
    if (!res.ok) throw new Error('無法取得可用模型列表');
    const models = await res.json();
    availableModels = models;

    // 填充 Embedding 模型下拉選單
    if ($selectEmbedding && models.embedding) {
      $selectEmbedding.innerHTML = models.embedding.map(m => 
        `<option value="${escapeHtml(m.name)}">${escapeHtml(m.display_name)}</option>`
      ).join('');
    }

    // 填充 LLM 模型下拉選單
    if ($selectLlm && models.llm) {
      $selectLlm.innerHTML = models.llm.map(m => 
        `<option value="${escapeHtml(m.name)}">${escapeHtml(m.display_name)}</option>`
      ).join('');
    }

    // 填充對話的 LLM 模型下拉選單
    if ($chatModelSelect && models.llm) {
      $chatModelSelect.innerHTML = models.llm.map(m => 
        `<option value="${escapeHtml(m.name)}">${escapeHtml(m.display_name)}</option>`
      ).join('');
    }

    // 如果目前已開啟筆記本，確保選中的模型是對齊的
    if (currentNotebook) {
      alignNotebookChatModel();
    }
  } catch (err) {
    console.error('動態載入模型失敗:', err);
  }
}

/**
 * 將聊天面板的模型下拉選單與目前開啟的筆記本 LLM 模型對齊
 */
function alignNotebookChatModel() {
  if (!$chatModelSelect || !currentNotebook) return;
  const targetModel = currentNotebook.llm_model;

  // 檢查下拉選單中是否存在該選項，若不存在則新增一個暫時的 option（防止 Ollama 離線或被刪除時顯示空白）
  const hasOption = Array.from($chatModelSelect.options).some(opt => opt.value === targetModel);
  if (!hasOption) {
    const opt = document.createElement('option');
    opt.value = targetModel;
    opt.textContent = `${targetModel} (設定的模型)`;
    $chatModelSelect.appendChild(opt);
  }
  $chatModelSelect.value = targetModel;
}

// ============================================================
// 頁面路由
// ============================================================

/**
 * 顯示指定頁面，隱藏其餘頁面
 * @param {'warehouse' | 'models' | 'notebook'} page - 要顯示的頁面
 */
function showPage(page) {
  currentPage = page;

  // 隱藏所有頁面
  document.querySelectorAll('.page').forEach(el => el.classList.remove('active'));
  const target = document.getElementById(`page-${page}`);
  if (target) target.classList.add('active');

  // 如果離開筆記本頁面，清除輪詢
  if (page !== 'notebook' && statusPollInterval) {
    clearInterval(statusPollInterval);
    statusPollInterval = null;
  }

  // 更新側邊欄導覽高亮
  document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));
  const navTarget = page === 'notebook' ? 'warehouse' : page;
  const navEl = document.querySelector(`.nav-item[data-page="${navTarget}"]`);
  if (navEl) navEl.classList.add('active');

  // 載入頁面資料
  if (page === 'warehouse') loadNotebooks();
  if (page === 'models') {
    loadModelStats();
    loadSettings();
  }
  if (page === 'settings') loadSettings();
}

async function loadSettings() {
  try {
    const res = await fetch('/api/settings');
    if (res.ok) {
      const data = await res.json();
      document.getElementById('input-gemini-key').value = data.gemini_api_key || '';
      const inputMistral = document.getElementById('input-mistral-key');
      if (inputMistral) {
        inputMistral.value = data.mistral_api_key || '';
      }
    }
  } catch (err) {
    console.error('無法載入設定:', err);
  }
}

document.getElementById('form-settings')?.addEventListener('submit', async (e) => {
  e.preventDefault();
  const apiKey = document.getElementById('input-gemini-key').value.trim();
  try {
    const res = await fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ gemini_api_key: apiKey }),
    });
    if (res.ok) {
      const statusEl = document.getElementById('settings-status');
      statusEl.style.display = 'inline';
      setTimeout(() => statusEl.style.display = 'none', 3000);
    }
  } catch (err) {
    alert('儲存失敗');
  }
});

document.getElementById('btn-delete-settings')?.addEventListener('click', async () => {
  if (!confirm('確定要刪除 Gemini API Key 嗎？')) return;
  try {
    const res = await fetch('/api/settings', { method: 'DELETE' });
    if (res.ok) {
      document.getElementById('input-gemini-key').value = '';
      alert('API 金鑰已從伺服器刪除');
    }
  } catch (err) {
    alert('刪除失敗');
  }
});

document.getElementById('form-settings-mistral')?.addEventListener('submit', async (e) => {
  e.preventDefault();
  const apiKey = document.getElementById('input-mistral-key').value.trim();
  try {
    const res = await fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mistral_api_key: apiKey }),
    });
    if (res.ok) {
      const statusEl = document.getElementById('settings-status-mistral');
      statusEl.style.display = 'inline';
      setTimeout(() => statusEl.style.display = 'none', 3000);
    }
  } catch (err) {
    alert('儲存失敗');
  }
});

document.getElementById('btn-delete-settings-mistral')?.addEventListener('click', async () => {
  if (!confirm('確定要刪除 Mistral API Key 嗎？')) return;
  try {
    const res = await fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mistral_api_key: '' }),
    });
    if (res.ok) {
      document.getElementById('input-mistral-key').value = '';
      alert('API 金鑰已從伺服器刪除');
    }
  } catch (err) {
    alert('刪除失敗');
  }
});


// 側邊欄導覽點擊
document.querySelectorAll('.nav-item').forEach(el => {
  el.addEventListener('click', (e) => {
    e.preventDefault();
    const page = el.dataset.page;
    if (page) showPage(page);
  });
});

// 返回按鈕
$btnBack.addEventListener('click', () => showPage('warehouse'));

// ============================================================
// 倉庫頁面 — 筆記本列表
// ============================================================

/**
 * 從 API 載入所有筆記本並渲染列表
 */
async function loadNotebooks() {
  try {
    const res = await fetch('/api/notebooks');
    if (!res.ok) throw new Error('載入失敗');
    const notebooks = await res.json();

    if (notebooks.length === 0) {
      $notebookList.innerHTML = '';
      $notebookEmpty.style.display = 'block';
      return;
    }

    $notebookEmpty.style.display = 'none';
    $notebookList.innerHTML = notebooks.map(nb => renderNotebookCard(nb)).join('');

    // 綁定卡片點擊事件
    $notebookList.querySelectorAll('.notebook-card').forEach(card => {
      card.addEventListener('click', (e) => {
        // 如果點擊的是刪除按鈕，不觸發開啟
        if (e.target.closest('.btn-delete')) return;
        const id = card.dataset.id;
        openNotebook(id);
      });
    });

    // 綁定刪除按鈕
    $notebookList.querySelectorAll('.btn-delete').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const id = btn.dataset.id;
        const title = btn.dataset.title;
        deleteNotebook(id, title);
      });
    });
  } catch (err) {
    console.error('載入筆記本失敗:', err);
    $notebookList.innerHTML = `<p style="color:var(--text-muted);padding:var(--space-md);">載入失敗，請重試。</p>`;
  }
}

/**
 * 渲染單一筆記本卡片的 HTML
 * @param {Object} nb - 筆記本資料
 * @returns {string} HTML 字串
 */
function renderNotebookCard(nb) {
  // 格式化檔案名稱，最多顯示 3 個
  const fileNames = (nb.files || []).slice(0, 3).join('、');
  const moreFiles = (nb.files || []).length > 3 ? `⋯ 等 ${nb.files.length} 個檔案` : '';
  const filesDisplay = fileNames + moreFiles;

  // 格式化日期
  const dateStr = formatDate(nb.created_at);

  return `
    <div class="notebook-card" data-id="${nb.id}">
      <div class="notebook-card-icon">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
      </div>
      <div class="notebook-card-body">
        <div class="notebook-card-title">${escapeHtml(nb.title)}</div>
        <div class="notebook-card-files">${escapeHtml(filesDisplay) || '無檔案'}</div>
      </div>
      <div class="notebook-card-meta">
        <span class="notebook-card-date">${dateStr}</span>
        <span class="pill pill-green">${escapeHtml(nb.embedding_model)}</span>
        <span class="pill pill-purple">${escapeHtml(nb.llm_model)}</span>
        <button class="btn-delete" data-id="${nb.id}" data-title="${escapeHtml(nb.title)}" title="刪除筆記本">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>
        </button>
      </div>
    </div>
  `;
}

/**
 * 刪除筆記本（含確認對話框）
 * @param {string} id - 筆記本 ID
 * @param {string} title - 筆記本標題
 */
async function deleteNotebook(id, title) {
  if (!confirm(`確定要刪除「${title}」嗎？此操作無法復原。`)) return;

  try {
    const res = await fetch(`/api/notebooks/${id}`, { method: 'DELETE' });
    if (!res.ok) throw new Error('刪除失敗');
    loadNotebooks();
  } catch (err) {
    console.error('刪除筆記本失敗:', err);
    alert('刪除失敗，請重試。');
  }
}

// ============================================================
// 新增筆記本 Modal
// ============================================================

/** 已選擇的檔案列表（由 DataTransfer 管理） */
let selectedFiles = new DataTransfer();

// 開啟 Modal
$btnNew.addEventListener('click', () => {
  $modalOverlay.classList.add('visible');
  $formNew.reset();
  selectedFiles = new DataTransfer();
  $fileList.innerHTML = '';
  $inputTitle.focus();
});

// 關閉 Modal
$btnModalClose.addEventListener('click', closeModal);
$modalOverlay.addEventListener('click', (e) => {
  if (e.target === $modalOverlay) closeModal();
});

function closeModal() {
  $modalOverlay.classList.remove('visible');
}

// 檔案拖放區域
$fileDropZone.addEventListener('click', () => $inputFiles.click());

$fileDropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  $fileDropZone.classList.add('dragover');
});

$fileDropZone.addEventListener('dragleave', () => {
  $fileDropZone.classList.remove('dragover');
});

$fileDropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  $fileDropZone.classList.remove('dragover');
  const files = e.dataTransfer.files;
  addFiles(files);
});

$inputFiles.addEventListener('change', () => {
  addFiles($inputFiles.files);
});

/**
 * 將檔案加入已選擇清單
 * @param {FileList} files - 檔案列表
 */
function addFiles(files) {
  for (const file of files) {
    if (file.type === 'application/pdf') {
      selectedFiles.items.add(file);
    }
  }
  $inputFiles.files = selectedFiles.files;
  renderFileList();
}

/** 渲染已選擇的檔案清單 */
function renderFileList() {
  const files = Array.from(selectedFiles.files);
  if (files.length === 0) {
    $fileList.innerHTML = '';
    return;
  }

  $fileList.innerHTML = files.map((f, i) => `
    <div class="file-item">
      <span>📄 ${escapeHtml(f.name)}</span>
      <span class="file-item-remove" data-index="${i}" title="移除">✕</span>
    </div>
  `).join('');

  // 綁定移除按鈕
  $fileList.querySelectorAll('.file-item-remove').forEach(btn => {
    btn.addEventListener('click', () => {
      const idx = parseInt(btn.dataset.index);
      const newDt = new DataTransfer();
      const files = Array.from(selectedFiles.files);
      files.forEach((f, i) => { if (i !== idx) newDt.items.add(f); });
      selectedFiles = newDt;
      $inputFiles.files = selectedFiles.files;
      renderFileList();
    });
  });
}

// 表單提交 — 新增筆記本
$formNew.addEventListener('submit', async (e) => {
  e.preventDefault();

  const title = $inputTitle.value.trim();
  const files = selectedFiles.files;
  const embeddingModel = $selectEmbedding.value;
  const llmModel = $selectLlm.value;

  if (!title || files.length === 0) return;

  // 顯示載入狀態
  $btnSubmit.disabled = true;
  $btnSubmitText.textContent = '上傳中...';
  $btnSubmitSpinner.style.display = 'inline-block';

  try {
    const formData = new FormData();
    formData.append('title', title);
    formData.append('embedding_model', embeddingModel);
    formData.append('llm_model', llmModel);
    for (const file of files) {
      formData.append('files', file);
    }

    const res = await fetch('/api/notebooks', {
      method: 'POST',
      body: formData,
    });

    if (!res.ok) throw new Error('建立失敗');

    closeModal();
    loadNotebooks();
  } catch (err) {
    console.error('建立筆記本失敗:', err);
    alert('建立筆記本失敗，請重試。');
  } finally {
    $btnSubmit.disabled = false;
    $btnSubmitText.textContent = '完成';
    $btnSubmitSpinner.style.display = 'none';
  }
});

// ============================================================
// 筆記本頁面
// ============================================================

/**
 * 開啟指定筆記本
 * @param {string} id - 筆記本 ID
 */
async function openNotebook(id) {
  currentNotebookId = id;

  try {
    const res = await fetch(`/api/notebooks/${id}`);
    if (!res.ok) throw new Error('載入失敗');
    currentNotebook = await res.json();

    // 對齊聊天選單預設選中模型
    alignNotebookChatModel();

    // 設定標題
    $notebookTitle.textContent = currentNotebook.title;

    // 切換到預設分頁（原文）
    switchTab('original');

    // 渲染原文分頁
    renderOriginalTab();

    // 渲染摘要分頁
    renderSummaryTab();

    // 渲染詳情分頁
    renderDetailsTab();

    // 渲染解析結果分頁
    renderParsedTab();
 
    // 載入聊天歷史
    loadChatHistory();

    // 顯示筆記本頁面
    showPage('notebook');

    // 如果仍在處理中，開始輪詢
    if (currentNotebook.vector_status === 'pending' || currentNotebook.vector_status === 'processing') {
      startStatusPolling(id);
    }

  } catch (err) {
    console.error('開啟筆記本失敗:', err);
    alert('開啟筆記本失敗，請重試。');
  }
}

/**
 * 開始輪詢筆記本狀態
 * @param {string} id - 筆記本 ID
 */
function startStatusPolling(id) {
  if (statusPollInterval) clearInterval(statusPollInterval);
  statusPollInterval = setInterval(async () => {
    try {
      const res = await fetch(`/api/notebooks/${id}`);
      if (!res.ok) return;
      const nb = await res.json();
      
      if (nb.vector_status !== currentNotebook.vector_status) {
        currentNotebook = nb;
        renderDetailsTab(); // 更新詳情頁面的狀態
        
        if (nb.vector_status === 'completed') {
          clearInterval(statusPollInterval);
          statusPollInterval = null;
          
          // 若無摘要則自動生成
          if (!nb.summary) {
            switchTab('summary');
            generateSummary();
          } else {
            renderSummaryTab();
          }
        } else if (nb.vector_status === 'failed') {
          clearInterval(statusPollInterval);
          statusPollInterval = null;
        }
      }
    } catch (e) {
      console.error('狀態輪詢錯誤:', e);
    }
  }, 3000);
}

// 分頁切換
$notebookTabs.addEventListener('click', (e) => {
  const btn = e.target.closest('.tab-btn');
  if (!btn) return;
  const tab = btn.dataset.tab;
  if (tab) switchTab(tab);
});

/**
 * 切換分頁
 * @param {'original' | 'summary' | 'details'} tab - 目標分頁
 */
function switchTab(tab) {
  // 更新按鈕狀態
  document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
  document.querySelector(`.tab-btn[data-tab="${tab}"]`)?.classList.add('active');

  // 更新面板可見性
  document.querySelectorAll('.tab-panel').forEach(panel => panel.classList.remove('active'));
  document.getElementById(`tab-${tab}`)?.classList.add('active');
}

/** 渲染原文分頁（PDF 檢視） */
function renderOriginalTab() {
  const files = currentNotebook.files || [];
  const uploadedFiles = currentNotebook.uploaded_files || [];

  if (files.length === 0 || uploadedFiles.length === 0) {
    $tabOriginal.innerHTML = '<p style="color:var(--text-muted);">此筆記本沒有任何檔案。</p>';
    return;
  }

  let html = '';

  // 如果多個檔案，顯示檔案選擇器（用原始檔名顯示）
  if (files.length > 1) {
    html += '<div class="pdf-file-selector">';
    files.forEach((file, i) => {
      html += `<button class="pdf-file-btn ${i === 0 ? 'active' : ''}" data-index="${i}">${escapeHtml(file)}</button>`;
    });
    html += '</div>';
  }

  // PDF iframe（使用伺服器端的 UUID 前綴檔名）
  html += `<iframe class="pdf-iframe" id="pdf-viewer" src="/uploads/${encodeURIComponent(uploadedFiles[0])}"></iframe>`;

  $tabOriginal.innerHTML = html;

  // 綁定檔案選擇器
  $tabOriginal.querySelectorAll('.pdf-file-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      $tabOriginal.querySelectorAll('.pdf-file-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const idx = parseInt(btn.dataset.index);
      document.getElementById('pdf-viewer').src = `/uploads/${encodeURIComponent(uploadedFiles[idx])}`;
    });
  });
}

/** 渲染摘要分頁 */
function renderSummaryTab() {
  const summary = currentNotebook.summary;

  if (summary) {
    $tabSummary.innerHTML = `
      <div class="summary-content">${renderMarkdown(summary)}</div>
      <div style="text-align:right;padding:var(--space-sm) var(--space-md);border-top:1px solid var(--border-light);">
        <button id="btn-regenerate-summary" style="font-size:0.8rem;padding:4px 12px;cursor:pointer;opacity:0.7;"
          title="重新生成摘要（會覆蓋現有摘要）">🔄 重新生成摘要</button>
      </div>
    `;
    renderMath($tabSummary);
    document.getElementById('btn-regenerate-summary')?.addEventListener('click', () => {
      if (confirm('確定要重新生成摘要嗎？現有摘要將被覆蓋。')) {
        generateSummary();
      }
    });
  } else {
    $tabSummary.innerHTML = `
      <div style="text-align:center;padding:var(--space-2xl) 0;">
        <p style="color:var(--text-muted);margin-bottom:var(--space-md);">尚未生成摘要</p>
        <button id="btn-generate-summary">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
          生成摘要
        </button>
      </div>
    `;

    // 綁定生成摘要按鈕
    document.getElementById('btn-generate-summary')?.addEventListener('click', generateSummary);
  }
}

/** 以 SSE 串流生成摘要 */
async function generateSummary() {
  const btn = document.getElementById('btn-generate-summary');
  if (btn) btn.disabled = true;

  // 建立串流容器
  $tabSummary.innerHTML = `<div class="summary-content summary-streaming-cursor" id="summary-stream"></div>`;
  const streamEl = document.getElementById('summary-stream');

  streamSSE(
    `/api/notebooks/${currentNotebookId}/summary`,
    { method: 'POST' },
    // 每收到一個 token
    (content) => {
      // 串流中保存原始字串
      streamEl.dataset.raw = (streamEl.dataset.raw || '') + content;
      streamEl.innerHTML = renderMarkdown(streamEl.dataset.raw);
      renderMath(streamEl);
    },
    // 串流完成
    (fullContent) => {
      streamEl.classList.remove('summary-streaming-cursor');
      streamEl.innerHTML = renderMarkdown(fullContent);
      renderMath(streamEl);
      // 更新本地狀態快取
      if (currentNotebook) currentNotebook.summary = fullContent;
    },
    // 錯誤處理
    (err) => {
      console.error('生成摘要失敗:', err);
      streamEl.classList.remove('summary-streaming-cursor');
      streamEl.innerHTML += `<p style="color:var(--red);">生成失敗，請重試。</p>`;
    }
  );
}

/** 渲染詳情分頁 */
function renderDetailsTab() {
  const nb = currentNotebook;
  const filesHtml = (nb.files || []).map(f => escapeHtml(f)).join('<br>');
  
  let statusHtml = '';
  let statusColor = 'var(--text-muted)';
  let btnHtml = '';

  if (nb.vector_status === 'completed') {
    statusHtml = '已完成';
    statusColor = 'var(--green, #0f9d58)';
  } else if (nb.vector_status === 'failed') {
    statusHtml = '失敗';
    statusColor = 'var(--red, #ea4335)';
    btnHtml = `<button id="btn-re-vectorize" style="margin-left:10px; padding: 2px 8px; font-size: 0.8rem; cursor:pointer;">手動向量化</button>`;
  } else {
    statusHtml = '處理中...';
    statusColor = 'var(--orange, #f29900)';
    btnHtml = `<button id="btn-re-vectorize" style="margin-left:10px; padding: 2px 8px; font-size: 0.8rem; cursor:pointer;">重新向量化</button>`;
  }

  $tabDetails.innerHTML = `
    <table class="details-table">
      <tr><th>創建時間</th><td>${formatDate(nb.created_at)}</td></tr>
      <tr><th>上次更新時間</th><td>${formatDate(nb.updated_at)}</td></tr>
      <tr><th>Embedding 模型</th><td><span class="pill pill-green">${escapeHtml(nb.embedding_model)}</span></td></tr>
      <tr><th>LLM 模型</th><td><span class="pill pill-purple">${escapeHtml(nb.llm_model)}</span></td></tr>
      <tr><th>向量化狀態</th><td><strong style="color:${statusColor};">${statusHtml}</strong> ${btnHtml}</td></tr>
      <tr><th>原始檔案</th><td>${filesHtml || '無'}</td></tr>
    </table>
  `;

  const btnVectorize = document.getElementById('btn-re-vectorize');
  if (btnVectorize) {
    btnVectorize.addEventListener('click', async () => {
      btnVectorize.disabled = true;
      btnVectorize.textContent = '觸發中...';
      try {
        const res = await fetch(`/api/notebooks/${nb.id}/vectorize`, { method: 'POST' });
        if (!res.ok) throw new Error('Failed');
        currentNotebook.vector_status = 'processing';
        renderDetailsTab();
        startStatusPolling(nb.id);
      } catch (e) {
        alert('觸發失敗');
        btnVectorize.disabled = false;
        btnVectorize.textContent = '重試';
      }
    });
  }
}

/** 渲染解析結果分頁 */
async function renderParsedTab() {
  if (!$tabParsed) return;
  $tabParsed.innerHTML = `
    <div style="text-align:center;padding:var(--space-2xl) 0;">
      <p style="color:var(--text-muted);margin-bottom:var(--space-md);">正在載入解析結果...</p>
      <span class="spinner" style="display:inline-block"></span>
    </div>
  `;

  try {
    const res = await fetch(`/api/notebooks/${currentNotebookId}/chunks`);
    if (!res.ok) throw new Error('載入分塊失敗');
    const data = await res.json();
    const chunks = data.chunks || [];
    const fullText = data.full_text || "";

    if (chunks.length === 0) {
      $tabParsed.innerHTML = `
        <div style="text-align:center;padding:var(--space-2xl) 0;color:var(--text-muted);">
          <p>${escapeHtml(data.message || '此筆記本尚無解析資料。')}</p>
        </div>
      `;
      return;
    }

    // 生成分塊卡片的 HTML
    let chunksHtml = `<div class="parsed-container">`;
    chunks.forEach((chunk, i) => {
      const text = chunk.text || "";
      const imageBase64 = chunk.image_base64;
      const imageExt = chunk.image_ext || "png";

      let imgHtml = '';
      if (imageBase64) {
        let mimeType = `image/${imageExt}`;
        if (mimeType === 'image/jpg') mimeType = 'image/jpeg';
        imgHtml = `
          <div class="parsed-chunk-image-wrapper">
            <img class="parsed-chunk-image" src="data:${mimeType};base64,${imageBase64}" alt="分塊附圖">
          </div>
        `;
      }

      chunksHtml += `
        <div class="parsed-chunk-card" id="parsed-chunk-${i}">
          <div class="parsed-chunk-badge">Chunk #${i + 1}</div>
          <div class="parsed-chunk-text">${escapeHtml(text)}</div>
          ${imgHtml}
        </div>
      `;
    });
    chunksHtml += `</div>`;

    // 格式化全文 HTML
    const fullTextHtml = `
      <div class="parsed-full-text-view">
        ${escapeHtml(fullText)}
      </div>
    `;

    // 組裝整體版面：切換開關、全文面板、分塊面板
    $tabParsed.innerHTML = `
      <div class="parsed-tab-wrapper">
        <div class="parsed-header-row">
          <div class="parsed-view-toggle">
            <button class="toggle-btn active" data-view="full">完整全文 (切片前)</button>
            <button class="toggle-btn" data-view="chunks">向量分塊 (切片後)</button>
          </div>
          <div class="parsed-header-info-text">
            <span id="parsed-info-full">呈現 PDF 讀取出的完整原始純文字</span>
            <span id="parsed-info-chunks" style="display:none;">共解析出 <strong>${chunks.length}</strong> 個向量檢索分塊</span>
          </div>
        </div>

        <div class="parsed-view-panel active" id="parsed-panel-full">
          ${fullTextHtml}
        </div>

        <div class="parsed-view-panel" id="parsed-panel-chunks">
          ${chunksHtml}
        </div>
      </div>
    `;

    // 綁定切換按鈕事件
    const toggleBtns = $tabParsed.querySelectorAll('.toggle-btn');
    const panelFull = $tabParsed.querySelector('#parsed-panel-full');
    const panelChunks = $tabParsed.querySelector('#parsed-panel-chunks');
    const infoFull = $tabParsed.querySelector('#parsed-info-full');
    const infoChunks = $tabParsed.querySelector('#parsed-info-chunks');

    toggleBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        // 更新按鈕 active 類別
        toggleBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');

        // 切換面板可見性
        const targetView = btn.dataset.view;
        if (targetView === 'full') {
          panelFull.classList.add('active');
          panelChunks.classList.remove('active');
          infoFull.style.display = 'inline';
          infoChunks.style.display = 'none';
        } else {
          panelFull.classList.remove('active');
          panelChunks.classList.add('active');
          infoFull.style.display = 'none';
          infoChunks.style.display = 'inline';
        }
      });
    });

  } catch (err) {
    console.error('載入解析結果失敗:', err);
    $tabParsed.innerHTML = `
      <div style="text-align:center;padding:var(--space-2xl) 0;color:var(--red);">
        <p>載入解析資料失敗，請確認檔案是否已上傳且已完成向量化。</p>
      </div>
    `;
  }
}

// ============================================================
// 聊天面板
// ============================================================

/** 載入聊天歷史 */
async function loadChatHistory() {
  $chatMessages.innerHTML = '';

  try {
    const res = await fetch(`/api/notebooks/${currentNotebookId}/chat/history`);
    if (!res.ok) throw new Error('載入聊天歷史失敗');
    const messages = await res.json();

    messages.forEach(msg => {
      appendChatBubble(msg.role, msg.content);
    });

    scrollChatToBottom();
  } catch (err) {
    console.error('載入聊天歷史失敗:', err);
  }
}

/**
 * 新增聊天氣泡
 * @param {'user' | 'assistant'} role - 角色
 * @param {string} content - 訊息內容
 * @returns {HTMLElement} 氣泡元素
 */
function appendChatBubble(role, content) {
  const bubble = document.createElement('div');
  bubble.className = `chat-bubble chat-bubble-${role}`;

  if (role === 'assistant') {
    bubble.innerHTML = `<div class="summary-content">${renderMarkdown(content)}</div>`;
    renderMath(bubble);
  } else {
    bubble.textContent = content;
  }

  $chatMessages.appendChild(bubble);
  scrollChatToBottom();
  return bubble;
}

/** 捲動聊天區域至底部 */
function scrollChatToBottom() {
  requestAnimationFrame(() => {
    $chatMessages.scrollTop = $chatMessages.scrollHeight;
  });
}

/** 傳送聊天訊息 */
async function sendMessage() {
  const message = $chatInput.value.trim();
  if (!message || !currentNotebookId) return;

  const llmModel = $chatModelSelect.value;
  const useReranker = $chatRerankCheckbox ? $chatRerankCheckbox.checked : true;

  // 清空輸入框
  $chatInput.value = '';
  $chatInput.style.height = 'auto';

  // 立即顯示使用者訊息
  appendChatBubble('user', message);

  // 建立助理氣泡（準備串流）
  const assistantBubble = appendChatBubble('assistant', '');
  assistantBubble.classList.add('summary-streaming-cursor');
  let rawContent = '';

  $btnSend.disabled = true;

  streamSSE(
    `/api/notebooks/${currentNotebookId}/chat`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, llm_model: llmModel, use_reranker: useReranker }),
    },
    // 每收到一個 token
    (content) => {
      rawContent += content;
      assistantBubble.innerHTML = `<div class="summary-content">${renderMarkdown(rawContent)}</div>`;
      renderMath(assistantBubble);
      scrollChatToBottom();
    },
    // 串流完成
    (fullContent) => {
      assistantBubble.classList.remove('summary-streaming-cursor');
      assistantBubble.innerHTML = `<div class="summary-content">${renderMarkdown(fullContent)}</div>`;
      renderMath(assistantBubble);
      $btnSend.disabled = false;
      scrollChatToBottom();
    },
    // 錯誤
    (err) => {
      console.error('聊天失敗:', err);
      assistantBubble.classList.remove('summary-streaming-cursor');
      assistantBubble.innerHTML = `<p style="color:var(--red);">回覆失敗：${escapeHtml(err.message || '請重試。')}</p>`;
      $btnSend.disabled = false;
      scrollChatToBottom();
    }
  );
}

// 傳送按鈕
$btnSend.addEventListener('click', sendMessage);

// Enter 傳送、Shift+Enter 換行
$chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

// 自動調整輸入框高度
$chatInput.addEventListener('input', () => {
  $chatInput.style.height = 'auto';
  $chatInput.style.height = Math.min($chatInput.scrollHeight, 120) + 'px';
});

// ============================================================
// 模型使用統計頁面
// ============================================================

/** 載入模型統計資料 */
async function loadModelStats() {
  try {
    const res = await fetch('/api/models/stats');
    if (!res.ok) throw new Error('載入統計失敗');
    const stats = await res.json();

    renderStatsSection('embedding-stats', stats.embedding || []);
    renderStatsSection('llm-stats', stats.llm || []);
  } catch (err) {
    console.error('載入模型統計失敗:', err);
  }
}

/**
 * 渲染統計區段
 * @param {string} sectionId - 區段容器 ID
 * @param {Array} models - 模型資料陣列
 */
function renderStatsSection(sectionId, models) {
  const container = document.querySelector(`#${sectionId} .stats-cards`);
  if (!container) return;

  if (models.length === 0) {
    container.innerHTML = '<p style="color:var(--text-muted);padding:var(--space-md);">尚無使用紀錄</p>';
    return;
  }

  container.innerHTML = models.map((model, i) => {
    const chartId = `chart-${sectionId}-${i}`;
    return `
      <div class="stats-model-card">
        <div class="stats-model-header" data-chart="${chartId}">
          <div>
            <span class="stats-model-name">${escapeHtml(model.model_name)}</span>
          </div>
          <div style="display:flex;align-items:center;gap:var(--space-sm);">
            <span class="stats-model-calls">總消耗 Token：<strong>${model.total_tokens}</strong></span>
            <svg class="stats-expand-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="6 9 12 15 18 9"/></svg>
          </div>
        </div>
        <div class="stats-chart-wrapper" id="wrapper-${chartId}">
          <canvas id="${chartId}" width="300" height="300"></canvas>
        </div>
      </div>
    `;
  }).join('');

  // 綁定展開/收合事件
  container.querySelectorAll('.stats-model-header').forEach((header, i) => {
    header.addEventListener('click', () => {
      const chartId = header.dataset.chart;
      const wrapper = document.getElementById(`wrapper-${chartId}`);
      const icon = header.querySelector('.stats-expand-icon');
      const isOpen = wrapper.classList.toggle('open');
      icon.classList.toggle('open', isOpen);

      // 如果展開且尚未建立圖表，建立之
      if (isOpen && !chartInstances[chartId]) {
        createPieChart(chartId, models[i]);
      }
    });
  });
}

/**
 * 建立 Chart.js 圓餅圖
 * @param {string} chartId - canvas 元素 ID
 * @param {Object} model - 模型統計資料
 */
function createPieChart(chartId, model) {
  const canvas = document.getElementById(chartId);
  if (!canvas) return;

  const notebooks = model.notebooks || [];
  if (notebooks.length === 0) return;

  // 柔和色系
  const pastelColors = [
    '#93c5fd', '#a5b4fc', '#c4b5fd', '#f9a8d4',
    '#fca5a5', '#fdba74', '#fcd34d', '#86efac',
    '#67e8f9', '#a78bfa',
  ];

  const labels = notebooks.map(nb => nb.title);
  const data = notebooks.map(nb => nb.tokens);
  const colors = notebooks.map((_, i) => pastelColors[i % pastelColors.length]);

  chartInstances[chartId] = new Chart(canvas, {
    type: 'doughnut',
    data: {
      labels,
      datasets: [{
        data,
        backgroundColor: colors,
        borderWidth: 0,
        hoverOffset: 6,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: true,
      cutout: '55%',
      plugins: {
        legend: {
          position: 'bottom',
          labels: {
            padding: 16,
            font: { family: "'Inter', sans-serif", size: 12 },
            color: '#3c4043',
            usePointStyle: true,
            pointStyleWidth: 10,
          },
        },
        tooltip: {
          backgroundColor: '#ffffff',
          titleColor: '#1a1a1a',
          bodyColor: '#3c4043',
          borderColor: '#e0e0e0',
          borderWidth: 1,
          padding: 12,
          cornerRadius: 8,
          titleFont: { family: "'Inter', sans-serif", weight: 600 },
          bodyFont: { family: "'Inter', sans-serif" },
          callbacks: {
            label: (ctx) => ` ${ctx.label}：${ctx.parsed} Tokens`,
          },
        },
      },
    },
  });
}

// ============================================================
// SSE 串流輔助函式
// ============================================================

/**
 * 使用 fetch + ReadableStream 讀取 SSE 串流
 * @param {string} url - API 端點
 * @param {RequestInit} options - fetch 選項
 * @param {function(string)} onToken - 收到 token 時的回呼
 * @param {function(string)} onDone - 串流完成時的回呼
 * @param {function(Error)} onError - 錯誤時的回呼
 */
async function streamSSE(url, options, onToken, onDone, onError) {
  try {
    const res = await fetch(url, options);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // 按行解析 SSE
      const lines = buffer.split('\n');
      buffer = lines.pop(); // 最後一行可能不完整，保留在 buffer

      let currentEvent = '';

      for (const line of lines) {
        if (line.startsWith('event:')) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          const dataStr = line.slice(5).trim();
          if (!dataStr) continue;

          try {
            const data = JSON.parse(dataStr);

            if (currentEvent === 'token') {
              onToken(data.content);
            } else if (currentEvent === 'done') {
              onDone(data.full_content);
              return;
            } else if (currentEvent === 'error') {
              throw new Error(data.error || '未知錯誤');
            }
          } catch {
            // 忽略解析失敗的行
          }
        } else if (line.trim() === '') {
          // 空行表示事件結束，重置事件類型
          currentEvent = '';
        }
      }
    }
  } catch (err) {
    if (onError) onError(err);
  }
}

// ============================================================
// Markdown 渲染器
// ============================================================

/**
 * 將 Markdown 文字轉為 HTML
 * 支援標題、粗體、斜體、列表、程式碼區塊、行內程式碼
 * @param {string} text - Markdown 原始文字
 * @returns {string} HTML 字串
 */
function renderMarkdown(text) {
  if (!text) return '';
  try {
    // 預處理：將 `[來源：章節名稱 (Chunk #N)]` 替換為帶有 data 屬性的 a 標籤
    let processedText = text.replace(/\[來源：(.*?)\s*\(Chunk\s*#(\d+)\)\]/g, (match, title, chunkNum) => {
      const idx = parseInt(chunkNum, 10) - 1;
      return `<a class="citation-link" data-chunk-index="${idx}" title="點擊跳轉至原文該段落: ${title}">[來源 ${chunkNum}]</a>`;
    });
    
    // 如果 LLM 輸出的格式簡化（例如：[來源 1] 或是 [Chunk 1]）
    processedText = processedText.replace(/\[來源\s*#?(\d+)\]/g, (match, chunkNum) => {
      const idx = parseInt(chunkNum, 10) - 1;
      return `<a class="citation-link" data-chunk-index="${idx}" title="點擊跳轉至該段落">[來源 ${chunkNum}]</a>`;
    });

    processedText = processedText.replace(/\[Chunk\s*#?(\d+)\]/g, (match, chunkNum) => {
      const idx = parseInt(chunkNum, 10) - 1;
      return `<a class="citation-link" data-chunk-index="${idx}" title="點擊跳轉至該段落">[來源 ${chunkNum}]</a>`;
    });

    return marked.parse(processedText);
  } catch (err) {
    console.error("Markdown 解析失敗:", err);
    return escapeHtml(text);
  }
}

/**
 * 點擊文獻標籤後跳轉並高亮對應的 Chunk 卡片
 * @param {number} chunkIndex - 分塊索引 (0-based)
 */
async function triggerCitationHighlight(chunkIndex) {
  // 1. 切換分頁至 'parsed'
  const parsedTabBtn = document.querySelector('.tab-btn[data-tab="parsed"]');
  if (parsedTabBtn) {
    parsedTabBtn.click();
  }
  
  // 2. 輪詢等待非同步載入的 Chunk 卡片
  let retries = 0;
  while (retries < 15) {
    const chunkCard = document.getElementById(`parsed-chunk-${chunkIndex}`);
    const toggleChunksBtn = document.querySelector('.toggle-btn[data-view="chunks"]');
    
    if (chunkCard && toggleChunksBtn) {
      // 3. 切換 parsed 內部的 View 為向量分塊
      toggleChunksBtn.click();
      
      // 4. 平滑滾動定位至該卡片
      chunkCard.scrollIntoView({ behavior: 'smooth', block: 'center' });
      
      // 5. 加入高亮動畫
      chunkCard.classList.remove('citation-highlight'); // 先清除舊的，防重複點擊
      void chunkCard.offsetWidth; // 觸發 reflow 讓動畫重新開始
      chunkCard.classList.add('citation-highlight');
      
      // 3秒後移除
      setTimeout(() => {
        chunkCard.classList.remove('citation-highlight');
      }, 3000);
      
      break;
    }
    await new Promise(resolve => setTimeout(resolve, 100));
    retries++;
  }
}

/**
 * 對指定的 DOM 元素進行 LaTeX 數學式渲染
 * @param {HTMLElement} element - 包含數學式的容器
 */
function renderMath(element) {
  if (typeof renderMathInElement === 'function') {
    renderMathInElement(element, {
      delimiters: [
        {left: '$$', right: '$$', display: true},
        {left: '\\[', right: '\\]', display: true},
        {left: '$', right: '$', display: false},
        {left: '\\(', right: '\\)', display: false}
      ],
      throwOnError: false
    });
  }
}

// ============================================================
// 工具函式
// ============================================================

/**
 * HTML 跳脫，防止 XSS
 * @param {string} str - 原始字串
 * @returns {string} 跳脫後的安全字串
 */
function escapeHtml(str) {
  if (!str) return '';
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

/**
 * 格式化日期為易讀格式
 * @param {string} dateStr - ISO 日期字串
 * @returns {string} 格式化後的日期
 */
function formatDate(dateStr) {
  if (!dateStr) return '—';
  try {
    const d = new Date(dateStr);
    const year = d.getFullYear();
    const month = String(d.getMonth() + 1).padStart(2, '0');
    const day = String(d.getDate()).padStart(2, '0');
    const hour = String(d.getHours()).padStart(2, '0');
    const minute = String(d.getMinutes()).padStart(2, '0');
    return `${year}/${month}/${day} ${hour}:${minute}`;
  } catch {
    return dateStr;
  }
}

// ============================================================
// 初始化
// ============================================================

document.addEventListener('DOMContentLoaded', () => {
  loadAvailableModels();
  showPage('warehouse');

  // 1. 側邊欄折疊/展開事件綁定
  const btnToggle = document.getElementById('btn-sidebar-toggle');
  const btnExpand = document.getElementById('btn-sidebar-expand');
  const sidebar = document.getElementById('sidebar');

  if (btnToggle && btnExpand && sidebar) {
    btnToggle.addEventListener('click', () => {
      sidebar.classList.add('collapsed');
      btnExpand.style.display = 'flex';
    });

    btnExpand.addEventListener('click', () => {
      sidebar.classList.remove('collapsed');
      btnExpand.style.display = 'none';
    });
  }

  // 2. 拖曳分割線 (Resizer Bar)
  const resizer = document.getElementById('resizer-bar');
  const chatPanel = document.getElementById('chat-panel');
  const notebookBody = document.getElementById('notebook-body');

  if (resizer && chatPanel && notebookBody) {
    resizer.addEventListener('mousedown', (e) => {
      e.preventDefault();
      resizer.classList.add('active');

      const startX = e.clientX;
      const startWidth = chatPanel.offsetWidth;
      const totalWidth = notebookBody.offsetWidth;

      function onMouseMove(e) {
        // 因為 chatPanel 在右邊，往左拉是寬度變大
        const deltaX = startX - e.clientX;
        let newWidth = startWidth + deltaX;

        // 限制在 20% 到 80% 之間
        const minWidth = totalWidth * 0.2;
        const maxWidth = totalWidth * 0.8;

        if (newWidth < minWidth) newWidth = minWidth;
        if (newWidth > maxWidth) newWidth = maxWidth;

        const pct = (newWidth / totalWidth) * 100;
        chatPanel.style.width = `${pct}%`;
      }

      function onMouseUp() {
        resizer.classList.remove('active');
        document.removeEventListener('mousemove', onMouseMove);
        document.removeEventListener('mouseup', onMouseUp);
      }

      document.addEventListener('mousemove', onMouseMove);
      document.addEventListener('mouseup', onMouseUp);
    });
  }

  // 3. 引用點擊事件委託 (Event Delegation)
  const chatMessages = document.getElementById('chat-messages');
  if (chatMessages) {
    chatMessages.addEventListener('click', async (e) => {
      const link = e.target.closest('.citation-link');
      if (!link) return;
      e.preventDefault();

      const chunkIndex = parseInt(link.getAttribute('data-chunk-index'), 10);
      if (!isNaN(chunkIndex)) {
        await triggerCitationHighlight(chunkIndex);
      }
    });
  }
});
