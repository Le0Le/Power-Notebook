# PNB — Privacy Notebook (智能學術論文閱讀助手)

**PNB** (Privacy Notebook) 是一款為學術研究與隱私安全打造的智能論文閱讀助理與 RAG 問答系統。本專案整合了高精度的 PDF 結構化切片（Marker）、多模態檢索增強生成（RAG）、以及一套專業的後台監控儀表板，支援 **Google Gemini**、**Mistral AI** 以及**本地端 Ollama/Transformers** 混合驅動。

---

## 🏗️ 系統架構

本系統採用前後端分離與模組化設計，包含兩個獨立運行的 Web 服務：

```mermaid
graph TD
    User([使用者]) -->|瀏覽器| Frontend["主應用前端 (Port 8000)"]
    User -->|瀏覽器| AdminUI["監控後台 (Port 8001)"]
    
    subgraph MainApp ["主應用服務 (FastAPI Server :8000)"]
        Frontend -->|API 請求| MainAPI[main.py]
        MainAPI -->|聊天 & 摘要| LLM[llm_service.py]
        MainAPI -->|PDF 切片 & 檢索| RAG[rag_service.py]
        MainAPI -->|資料庫讀寫| DB[(database.py SQLite)]
    end
    
    subgraph AdminDash ["後台監控服務 (FastAPI Server :8001)"]
        AdminUI -->|監控數據| AdminAPI[admin_dashboard.py]
        AdminAPI -->|讀取日誌| Logger[notebook_logger.py]
        AdminAPI -->|模擬 RAG| RAG
        AdminAPI -->|硬體監控| HW["psutil & nvidia-smi"]
    end
    
    LLM -->|多模態生成| Gemini["Google Gemini 2.5/3.5"]
    LLM -->|Mistral 生成| Mistral["Mistral Large/Small/Pixtral"]
    LLM -->|本地生成| Ollama["本地 Ollama (Qwen 3.5/3.6)"]
    RAG -->|PDF 結構化提取| Marker["Marker-PDF 引擎"]
    RAG -->|向量嵌入| EmbedModels["Gemini Embedding 2 / Jina CLIP v2 / Qwen-VL"]
```

---

## 🔍 PDF 結構化切片技術細節

在 PNB 系統中，PDF 檔案的結構化解析與切片是整個 RAG 多模態問答品質的基石。系統拋棄了傳統粗暴的字符滑動窗口分塊，改用以下核心技術鏈路：

### 1. 結構感知解析引擎 (Structure-aware PDF Parsing)
*   **技術底層**：整合 **Marker-PDF** 深度學習解析引擎，結合視覺版面分析（Layout Analysis）與 OCR 文字識別技術。
*   **元素分類提取**：能精準地將 PDF 內容進行語義標記，並分類提取為四種原生結構：
    *   `text`：純文字段落。
    *   `table`：學術圖表與表格，自動轉換為標準的 Markdown 或 HTML 格式，確保表格內部關聯結構不被截斷打亂。
    *   `image`：論文插圖、數據折線圖、架構圖等，自動提取高解析度影像並轉換為 Base64 格式儲存於資料庫。
    *   `heading`：章節層級標題，用以建構論文的邏輯目錄樹。

### 2. 層級上下文注入技術 (Hierarchy Context Injection)
*   **痛點解決**：傳統分塊在被檢索召回時，由於缺乏前後文，LLM 無法得知該分塊屬於哪一章節，容易導致回答張冠李戴。
*   **解決方案**：在切片時，系統會自動向上追溯 Markdown 語法樹的標題節點，建構層級標題路徑（例如：`[來源：1. Introduction > 1.2 Research Background]`），並將其做為 Header 強制注入到該分塊的文字最前端。
*   **效果**：保證 LLM 即使只拿到局部切片，也能立即理解其所處的學術脈絡與語意背景。

### 3. 基於 Token 密度的動態分塊 (Token-density Chunking)
*   **長度控制**：採用 Hugging Face 的 Fast Tokenizer 針對目標 Embedding 模型（如 Jina/Gemini）的詞表進行即時 Token 計算，確保每個切片長度嚴格控制在最優區間（預設為 512 或 1024 tokens）。
*   **標題邊界對齊**：切片邊界會自動與 Markdown 的標題行對齊，避免將同一個小節的文字強行攔腰斬斷，保障知識點的語意完整。

### 4. 多模態影像切片儲存與檢索
*   當檢索到包含圖片的切片時，系統會從 SQLite 中將該圖片的 Base64 數據提取出來，並以 `image_url` (OpenAI 規範) 或 `Part` (Gemini 規範) 的多模態格式包裝進訊息歷史中發送給 LLM。這使多模態大模型（如 Gemini 2.5 Flash 或 Pixtral 12B）能夠「看見」論文的圖表，直接分析圖表中的視覺細節並給予回答。

---

## 💻 網站功能環節與細節說明

### 一、 主應用前端頁面 (Port 8000)

本頁面為使用者的主要工作台，採用乾淨、純白、Google 極簡風的 Clean White 視覺設計，並融入暗黑科技感的霓虹元素，提供極佳的學術閱讀環境。

#### 1. 品牌視覺與極致空間佈局
*   **PNB 品牌標誌**：頁面 Title 與 Favicon 標誌全面置換。頂部展示融合了「大寫字母 P、科研筆記本與閃電能量」的霓虹 Logo，呈現科技感與專業學術氛圍。
*   **可收折側邊欄 (Collapsible Sidebar)**：
    *   左側的模型與倉庫導覽列支援一鍵收折，點擊收折按鈕後，側邊欄會平滑滑出並過渡到 `0px` 寬度（配合 `opacity: 0`），釋放螢幕空間。
    *   當側邊欄收折時，左上角會出現一個懸浮的圓形展開按鈕，點擊即可流暢還原側邊欄。
*   **拖曳調整比例 (Resizable Layout)**：
    *   原文閱讀區與 AI 對話框中間設有寬度為 `6px` 的垂直分割條（`#resizer-bar`）。
    *   滑鼠移入或拖曳時，分割條會亮起霓虹藍高亮並帶有呼吸陰影；按住即可自由左右拖拉，以百分比動態調整兩側寬度，且強制限制在 `20% 到 80%` 之間防止版面被遮擋。

#### 2. 新增筆記本彈窗 (Modal Panel)
*   點選左側「新增筆記本」按鈕可彈出置中視窗。
*   使用者可自訂筆記本名稱、上傳多個學術 PDF 文件，並從下拉選單中為該筆記本指派特定的 **Embedding 模型**（如 Gemini Embedding 2、Jina CLIP v2 或 Qwen-VL）與 **LLM 模型**（如 Gemini 3.5 Flash 或本地 Qwen 3.6）。

#### 3. 倉庫列表管理 (Warehouse)
*   以條列式卡片展示所有已建立的筆記本。
*   每個卡片直觀地顯示其標題、上傳的 PDF 檔案名稱（最多顯示 3 個）、創建時間，並以**綠色標籤**標示所用的 Embedding 模型，以**紫色標籤**標示所用的 LLM 模型。卡片右側設有紅色的「刪除」按鈕以方便管理。

#### 4. 模型管理與使用統計 (Models)
*   **API 金鑰卡片**：提供金鑰管理卡片，供使用者動態輸入、儲存或刪除 Google Gemini 與 Mistral AI 的 API 金鑰。金鑰會安全寫入伺服器端的 `.env` 設定檔中。
*   **模型統計與圓餅圖**：即時統計每個 Embedding 模型與 LLM 模型在資料庫中的累計使用次數。點選任一模型卡片即可向下展開，透過 **Chart.js 圓餅圖** 即時展示各個筆記本佔用該模型資源的百分比。

---

### 二、 筆記本詳情與 RAG 閱讀區

進入個別筆記本後，版面會分為左側的「論文閱讀區」與右側的「AI 對話面板」。

#### 1. 論文閱讀區 (分頁切換)
*   **原文 (Original) 分頁**：載入 PDF 原文閱讀器，完整保留學術論文原始的排版、字型、公式與圖表。
*   **摘要 (Summary) 分頁**：
    *   當使用者點擊「生成摘要」時，系統會自動在後端調用專門為學術統整優化的 Prompt 指令（強制指令置底並加入長度限制），請 LLM 生成論文的架構化精華。
    *   摘要內容包含：*研究背景與動機*、*核心方法與技術創新*、*實驗設計與關鍵結果*、*研究結論與展望*，並全程使用繁體中文。
*   **解析結果 (Parsed) 分頁**：
    *   **完整全文**：展示 PDF 讀取出的完整原始 Markdown 純文字，供使用者快速檢索。
    *   **向量分塊 (Chunks)**：展示經由 Marker 結構化解析後的卡片列表。每個卡片帶有 `Chunk #N` 編號，直觀地顯示純文字段落、表格 HTML，且**如果該分塊包含圖表，會直接在卡片中顯示對應的圖片影像**，讓資料結構完全透明。
*   **詳情 (Details) 分頁**：以表格方式列出該筆記本的建立時間、最後更新時間、原始檔案名稱以及詳細的模型配置。

#### 2. AI 對話面板 (Chat Panel)
*   **即時切換模型**：對話框底部設有下拉選單，使用者在對話過程中可隨時切換使用的 LLM 模型（如 Gemini、Mistral、Pixtral 或本地 Qwen 2.5/3.5/3.6）。
*   **自適應動態 Top-K 檢索**：
    *   啟用後，檢索器會自動評估切片的相關性得分。
    *   若分數低於 `0.30`，將進行硬性過濾排除；若檢測到得分斷崖跌落（得分差大於 `0.35` 且分數低於 `0.50`），將進行**斷崖式截斷**以防無關雜訊干擾 LLM。
    *   若相關切片數量龐大（分數 $\ge 0.60$），則自適應將 context 數量放寬至上限 `12`，保證回答的深度。
*   **防幻想誠實告知機制**：若檢索到的切片皆與問題無關，LLM 系統提示詞會要求模型必須在回答開頭誠實且明確地告知「在提供的論文段落中，資訊不足以完整回答此問題」，隨後才進行其學術補充，避免幻想或硬湊答案。
*   **行內文獻高亮跳轉 (Inline Citation Highlight) 【核心特色】**：
    *   當 AI 在對話中使用論文某段落作為論據時，回答的文字中會自動產生 `[來源 N]`（或 `[Chunk N]`）的綠色小標籤。
    *   **點擊標籤**後，左側的論文閱讀區會**一鍵自動切換至「解析結果」分頁**，並切換至「向量分塊」面板。
    *   頁面會平滑滾動（`smooth scroll`）使對應的 `Chunk #N` 卡片置中，並為該卡片套用 `.citation-highlight` 樣式，使其邊框亮起並進行 **3 秒的霓虹高亮閃爍動畫**，讓使用者以極高效率對比原文。

---

### 三、 後台監控儀表板 (Port 8001)

此後台為管理員與研究人員設計，採用暗色主題（Dark Mode）專業面板，用以即時觀測 RAG 系統的底層運行狀態。

#### 1. 即時硬體監控 (Hardware monitor)
*   調用 `psutil` 與 `nvidia-smi` API，以動態儀表與折線圖實時監控系統資源：
    *   CPU 與 RAM 佔用百分比。
    *   NVIDIA GPU 核心負載、VRAM 顯存佔用量（精準至 MB，防範本地模型 OOM）。
    *   顯示卡即時核心溫度與功耗（W）。

#### 2. 切片視覺化視覺看板
*   將資料庫中特定筆記本的向量切片依據 `text`（純文字）、`table`（表格）、`image`（圖片）、`heading`（標題）四種類型分門別類展示，支援展開 Base64 原始影像與 Markdown 原始排版。

#### 3. RAG 模擬檢索器 (Simulated Retriever)
*   提供一個手動輸入框，允許管理員輸入任意 Query，直接向 SQLite 向量庫模擬搜尋。
*   搜尋結果會即時返回 Top-K 命中的切片內容，並以**相似度分數能量條 (百分比%)** 呈現排序，以便調優 Embedding 機制。

#### 4. 日誌串流追蹤 (Log Streamer)
*   以實時串流方式，展示當前筆記本在進行摘要生成或對話時產生的細緻步驟日誌。
*   日誌包含每次檢索的過濾統計（如 `原始召回 20 個 -> 動態篩選後保留 7 個`）、保留切片的原始相似度得分，以及斷崖式過濾判定的文字軌跡，實現系統透明化。

---

## ⚡ 快速開始

### 環境需求
本專案推薦使用 **`uv`** 作為 Python 包管理工具，它可以大幅縮短虛擬環境建立與依賴安裝的時間。本專案底層支援 NVIDIA GPU 運算。

#### 1. 安裝與同步依賴
```bash
# 使用 uv 安裝並同步所有依賴項目
uv sync
```

#### 2. 設定環境變數
在專案根目錄下建立或修改 `.env` 檔案，加入您的 API 金鑰（也可以透過網頁前端設定卡片直接輸入）：
```env
GEMINI_API_KEY=your_gemini_api_key_here
MISTRAL_API_KEY=your_mistral_api_key_here
```

#### 3. 啟動服務

##### 啟動主應用服務 (Port 8000)
```bash
uv run python main.py
```

##### 啟動後台監控服務 (Port 8001)
```bash
uv run python admin_dashboard.py
```
