# Custom NotebookLM 專案開發與測試任務清單 (TODO)

本任務清單供 Antigravity IDE 或其他 AI 代理模型直接讀取與跟進執行。目前主專案核心功能已大致就緒，正處於 **「PDF 提取器升級為 MinerU GPU 版的評估測試」** 階段。

---

## 1. 服務管理與狀態
由於本地沙盒環境會定期重啟，在此列出伺服器重新啟動指令。
* **重啟主伺服器 (Port 8000)**:
  `powershell -Command ".venv\Scripts\python.exe main.py"`
* **重啟監控儀表板 (Port 8001)**:
  `powershell -Command ".venv\Scripts\python.exe admin_dashboard.py"`

---

## 2. 核心開發任務狀態 (主專案)
* [x] **依賴升級**：將 pdf 提取器由 PyMuPDF 更換為 `marker-pdf`。
* [x] **結構感知切片**：在 `rag_service.py` 實作層級區分切片（如 `text`、`table`、`image`、`heading`）。
* [x] **後台監控修復**：
  * [x] 修復文字卡片在後端儀表板高度折疊、文字隱藏的 CSS Class 衝突（已改為 `chunk-type-text`）。
  * [x] 優化向量比對接口，當向量庫為空時在前端拋出具體的錯誤解決說明（重建並使用 Gemini Embedding 2）。

---

## 3. MinerU GPU (CUDA 12.4) 獨立測試任務 (當前重點)
為避免污染主專案依賴，所有 MinerU (v3.0+) 測試皆在獨立沙盒 `scratch/mineru_test/` 下進行，且已配置 PyTorch GPU 支援以配合 RTX 5060 Ti。

* [x] **沙盒環境初始化**：
  在 `scratch/mineru_test/` 建立秒級虛擬環境並成功完成依賴下載（PyTorch 2.6.0+cu124、MinerU 3.2.1 均已就緒）。
* [x] **修復 Windows 編碼問題**：
  * [x] 將安裝指令與日誌改為 ASCII 英文，防止 Big5 解析 UnexpectedToken 語法錯誤。
  * [x] 移除 Python 輸出中的 Unicode Emoji (❌, ✨)，防止 `cp950` 解碼拋出 `UnicodeEncodeError`。
* [/] **執行 PDF 提取測試** (待執行)：
  * **任務**：運行位於 `scratch/mineru_test/test_extract.py` 的測試腳本。
  * **指令**：
    `powershell -Command ".\scratch\mineru_test\venv_mineru\Scripts\python.exe scratch/mineru_test/test_extract.py"`
  * **備註**：**首次執行時，MinerU 會自動下載約 20GB+ 的預訓練模型權重到用戶家目錄中（C:\Users\leole\）**。請確保有足夠的硬碟空間且網路暢通。
* [ ] **提取質量與效能評估** (未開始)：
  * **指標**：評估 GPU 模式下的提取耗時，並檢查輸出目錄（`scratch/mineru_test/output`）中的 Markdown 公式轉換（LaTeX）與表格 HTML 還原質量。
* [ ] **主專案整合評估** (未開始)：
  * **任務**：評估是否將主專案的解析器全面切換為 MinerU（建議採用 Docker 微服務或子行程 CLI 隔離方式，不建議直接裝入主虛擬環境，防止 PyTorch/CUDA 版本衝突）。
