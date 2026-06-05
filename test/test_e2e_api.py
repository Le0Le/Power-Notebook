"""
端到端 API 整合測試腳本 (test_e2e_api.py)

本檔案的功用：
透過 HTTP 請求，測試 Study Tool 的後端 API (FastAPI) 是否成功運行。
測試內容包含：
1. 自動載入本地 .env 中的 Gemini API 金鑰並設定。
2. 自動偵測本地 Ollama 服務中已下載的可用模型，作為切換提問的模型。
3. 建立測試 PDF 文件並建立筆記本（使用 jinaai/jina-clip-v2 嵌入模型）。
4. 輪詢筆記本狀態，直到 PDF 向量化處理完成。
5. 呼叫摘要生成端點，進行 SSE（Server-Sent Events）串流傳輸測試。
6. 使用第一個模型 (Gemini) 進行 RAG 聊天提問，驗證 SSE 串流。
7. 切換為第二個模型 (本地 Ollama 模型) 進行 RAG 聊天提問，驗證 SSE 串流。
8. 驗證 Token 模型呼叫次數統計資訊。
"""

import requests
import json
import time
import sys
import os
from dotenv import load_dotenv

# 解決控制台輸出 Unicode 編碼問題
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 載入專案 .env 檔
load_dotenv()

BASE_URL = "http://127.0.0.1:8000"

# 引入 ollama_helper 以獲取正確的 Ollama 連線 IP
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from ollama_helper import get_ollama_base_url
except ImportError:
    def get_ollama_base_url():
        return "http://localhost:11434"

def print_header(title):
    print(f"\n{'='*60}\n▶ {title}\n{'='*60}")

def detect_local_ollama_model():
    """
    從本地 Ollama 自動偵測可用的模型。
    優先尋找帶有 qwen, deepseek, llama 的模型，並優先選擇輕量模型 (1.5b) 以免擠爆 GPU 顯存。
    """
    base_url = get_ollama_base_url()
    print(f"正在偵測本地 Ollama 服務模型... (Base URL: {base_url})")
    try:
        res = requests.get(f"{base_url}/api/tags", timeout=2)
        if res.status_code == 200:
            models = res.json().get("models", [])
            if models:
                print("  偵測到以下本地 Ollama 模型：")
                for m in models:
                    print(f"    - {m['name']}")
                # 優先選擇含有 1.5b 的 Qwen 模型，以節省顯存
                for m in models:
                    name_lower = m["name"].lower()
                    if "qwen" in name_lower and ("1.5b" in name_lower or "1b" in name_lower):
                        return m["name"]
                # 其次尋找 qwen 優先
                for m in models:
                    if "qwen" in m["name"].lower():
                        return m["name"]
                # 尋找 deepseek 或 llama
                for m in models:
                    if "deepseek" in m["name"].lower() or "llama" in m["name"].lower():
                        return m["name"]
                return models[0]["name"]
    except Exception as e:
        print(f"  ⚠️ 無法連線至 Ollama 服務進行自動偵測：{e}")
    print("  無法偵測到 Ollama 模型，將使用預設的 'qwen2.5:1.5b' 進行測試。")
    return "qwen2.5:1.5b"

def handle_sse_stream(response, prefix=""):
    """解析並顯示 SSE 串流中的文字"""
    full_content = ""
    for line in response.iter_lines():
        if line:
            decoded_line = line.decode('utf-8')
            if decoded_line.startswith("data: "):
                try:
                    data_json = json.loads(decoded_line[6:])
                    if "content" in data_json:
                        content = data_json["content"]
                        print(content, end="", flush=True)
                        full_content += content
                    elif "full_content" in data_json:
                        print(f"\n\n{prefix} 串流結束！")
                except Exception:
                    pass
    return full_content

def run_e2e_test():
    print_header("自製 NotebookLM - 完整功能端到端 (E2E) 整合測試")

    # 1. 取得 API Key
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("❌ 錯誤：未在 .env 中找到 GEMINI_API_KEY，請先設定您的環境變數。")
        return False

    # 2. 偵測本地 Ollama 模型
    local_llm = detect_local_ollama_model()
    print(f"👉 切換測試使用的本地模型為: {local_llm}")

    # 3. 設定 API 金鑰
    print("\n[Step 1] 設定系統 API 金鑰...")
    res = requests.post(f"{BASE_URL}/api/settings", json={"gemini_api_key": api_key})
    if res.status_code == 200:
        print("✅ API 金鑰設定成功！")
    else:
        print(f"❌ 金鑰設定失敗: {res.text}")
        return False

    # 4. 取得測試 PDF 檔案路徑
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_pdf_path = os.path.join(project_dir, "teest", "Multi-Scale Attention.pdf")
    if not os.path.exists(test_pdf_path):
        # 嘗試尋找 uploads 底下的 pdf
        uploads_dir = os.path.join(project_dir, "uploads")
        if os.path.exists(uploads_dir):
            pdfs = [f for f in os.listdir(uploads_dir) if f.endswith(".pdf")]
            if pdfs:
                test_pdf_path = os.path.join(uploads_dir, pdfs[0])

    print(f"\n[Step 2] 使用測試 PDF 文件：{test_pdf_path}...")
    if not os.path.exists(test_pdf_path):
        print(f"❌ 找不到測試 PDF 檔案：{test_pdf_path}")
        return False
    print("✅ 測試 PDF 檔案確認存在！")

    # 5. 上傳檔案並建立筆記本 (使用 Jina CLIP v2 進行向量化)
    embed_model = "jinaai/jina-clip-v2"
    first_llm = "gemini-3.5-flash"
    
    print(f"\n[Step 3] 上傳 PDF 並建立筆記本 (Embedding: {embed_model})...")
    notebook_id = None
    with open(test_pdf_path, "rb") as f:
        files = {"files": (os.path.basename(test_pdf_path), f, "application/pdf")}
        data = {
            "title": "E2E 測試筆記本 - 多尺度注意力",
            "embedding_model": embed_model,
            "llm_model": first_llm
        }
        res = requests.post(f"{BASE_URL}/api/notebooks", data=data, files=files)
        
        if res.status_code == 201:
            notebook = res.json()
            notebook_id = notebook["id"]
            print(f"✅ 筆記本建立成功！ID: {notebook_id}")
        else:
            print(f"❌ 筆記本建立失敗: {res.text}")
            return False

    # 6. 等待向量化完成
    print("\n[Step 4] 輪詢等待 PDF 解析與向量化處理完成...")
    max_retries = 120
    vector_success = False
    for i in range(max_retries):
        res = requests.get(f"{BASE_URL}/api/notebooks/{notebook_id}")
        if res.status_code == 200:
            status = res.json().get("vector_status")
            print(f"  [第 {i+1} 次檢查] 目前向量化狀態: {status}")
            if status == "completed":
                print("✅ 向量化處理成功完成！")
                vector_success = True
                break
            elif status == "failed":
                print("❌ 向量化處理失敗！請檢查後端日誌。")
                break
        time.sleep(3)
    
    if not vector_success:
        print("❌ 向量化等待超時或處理失敗！")
        return False

    # 7. 測試生成摘要 (使用預設 Gemini 模型)
    print("\n[Step 5] 測試生成摘要 (SSE 串流)...")
    res = requests.post(f"{BASE_URL}/api/notebooks/{notebook_id}/summary", stream=True)
    if res.status_code == 200:
        print("  [摘要串流輸出開始] ----\n")
        handle_sse_stream(res, prefix="[摘要]")
        print("\n  [摘要串流輸出結束] ----")
    else:
        print(f"❌ 摘要生成失敗: {res.text}")

    # 8. 測試第一輪聊天提問 (使用 gemini-3.5-flash)
    print(f"\n[Step 6] 測試第一輪提問 (驗證首頁注入，詢問文章標題，模型: {first_llm})...")
    chat_payload = {"message": "這篇論文的完整標題是什麼？請用繁體中文直接回答標題。", "llm_model": first_llm}
    res = requests.post(f"{BASE_URL}/api/notebooks/{notebook_id}/chat", json=chat_payload, stream=True)
    if res.status_code == 200:
        print(f"  Q: {chat_payload['message']}")
        print("  A: ", end="")
        handle_sse_stream(res, prefix="[Gemini 對話]")
    else:
        print(f"❌ 提問失敗: {res.text}")

    # 9. 測試第二輪聊天提問 - 切換模型為本地 Ollama
    print(f"\n[Step 7] 切換模型！測試第二輪提問 (驗證本地 LLM 與首頁注入，詢問作者，模型: {local_llm})...")
    chat_payload = {"message": "這篇論文的作者是誰？請用簡短繁體中文回答。", "llm_model": local_llm}
    res = requests.post(f"{BASE_URL}/api/notebooks/{notebook_id}/chat", json=chat_payload, stream=True)
    if res.status_code == 200:
        print(f"  Q: {chat_payload['message']}")
        print("  A: ", end="")
        handle_sse_stream(res, prefix="[Ollama 對話]")
    else:
        print(f"❌ 切換模型提問失敗: {res.text}")

    # 10. 驗證 Token 統計
    print("\n[Step 8] 取得並驗證模型 Token 呼叫次數統計...")
    stats_res = requests.get(f"{BASE_URL}/api/models/stats")
    if stats_res.status_code == 200:
        stats_data = stats_res.json()
        print("  ✅ 成功取得模型統計：")
        print(f"  {json.dumps(stats_data, indent=4, ensure_ascii=False)}")
    else:
        print("  ❌ 無法取得模型統計")

    print("\n🎉 E2E 測試流程執行完成！")
    return True

if __name__ == "__main__":
    run_e2e_test()
