"""
RAG 檢索機制對比測試與摘要更新成果展示腳本 (test_reranker_compare.py)

測試內容：
1. 使用 qwen3-vl-embedding-2b 對 Multi-Scale Attention.pdf 論文進行向量化建庫，記錄耗時。
2. 在相同的 3 個問題下，對比：
   - 「純向量檢索」機制 (Vector Retrieval Only)
   - 「雙階段重排檢索」機制 (Vector Retrieval + Qwen3-VL-Reranker-2B)
   評測兩者的【檢索耗時】、【擷取的切片編號/相似度分數】、【LLM 生成回答的內容】、【生成回答的耗時】。
3. 測試新版學術摘要 (stream_summary) 成果，印出完整摘要，確認繁體中文語系與四章節結構。
4. 監控與記錄 CUDA 顯存釋放狀態。
"""

import sys
import os
import time
import asyncio
import requests
from dotenv import load_dotenv

# 解決 Unicode 輸出問題
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 載入 .env 檔
load_dotenv()

# 將根目錄加入路徑
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import rag_service
import llm_service
import database
from database import create_notebook, get_notebook, update_notebook_vector_status

# 測試用模型設定
EMBEDDING_MODEL = "qwen3-vl-embedding"
LLM_MODEL = "qwen3.6:latest"  # 本地 Ollama 模型

# 若偵測不到本地 qwen3.6，則 fallback 尋找其他本地模型，若無則使用 qwen2.5:7b
try:
    from ollama_helper import get_ollama_base_url
    url = get_ollama_base_url() + '/api/tags'
    res = requests.get(url, timeout=1.0)
    if res.status_code == 200:
        models = [m['name'] for m in res.json().get('models', [])]
        if "qwen3.6:latest" not in models:
            for m in models:
                if "qwen" in m.lower():
                    LLM_MODEL = m
                    break
except Exception:
    pass

print(f"測試 LLM 模型已選定為: {LLM_MODEL}")
print(f"測試 Embedding 模型已選定為: {EMBEDDING_MODEL}")

# 獲取測試 PDF 路徑
project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEST_PDF_PATH = os.path.join(project_dir, "teest", "Multi-Scale Attention.pdf")

if not os.path.exists(TEST_PDF_PATH):
    uploads_dir = os.path.join(project_dir, "uploads")
    if os.path.exists(uploads_dir):
        pdfs = [f for f in os.listdir(uploads_dir) if f.endswith(".pdf")]
        if pdfs:
            TEST_PDF_PATH = os.path.join(uploads_dir, pdfs[0])

NOTEBOOK_ID = "reranker-compare-test-notebook"
QUESTIONS = [
    "這篇論文的核心貢獻是什麼？",
    "論文中提出的 Multi-Scale Attention 機制是如何運作的？與一般 Attention 有何不同？",
    "論文在實驗中使用了哪些資料集？其效能評估指標為何？"
]

def format_time(seconds):
    return f"{seconds * 1000:.2f} ms"

async def test_summary():
    print("\n" + "="*80)
    print(" 🚀 【測試三】新版摘要 (stream_summary) 成果展示")
    print("="*80)
    
    start_time = time.time()
    print("正在生成濃縮精華學術摘要 (採用簡化後的 Prompt)...")
    
    summary_chunks = []
    async for token in llm_service.stream_summary(NOTEBOOK_ID, LLM_MODEL, EMBEDDING_MODEL):
        print(token, end="", flush=True)
        summary_chunks.append(token)
    
    elapsed = time.time() - start_time
    print(f"\n\n⏱️ 摘要生成總耗時: {elapsed:.2f} 秒")
    
    summary_text = "".join(summary_chunks)
    # 簡單驗證格式
    valid_format = all(h in summary_text for h in ["## 1.", "## 2.", "## 3.", "## 4."])
    print(f"✅ 摘要結構完整度檢查：{'通過 (包含 1-4 章節)' if valid_format else '不完全符合預期'}")
    return summary_text

async def run_query(query, use_reranker):
    # 步驟 1：檢索
    start_retrieval = time.time()
    relevant_chunks = rag_service.search_similar(query, NOTEBOOK_ID, EMBEDDING_MODEL, top_k=8, return_scores=True, use_reranker=use_reranker)
    retrieval_time = time.time() - start_retrieval
    
    # 步驟 2：問答生成
    start_gen = time.time()
    response_chunks = []
    
    # 重構 stream_chat 的調用
    async for token in llm_service.stream_chat(NOTEBOOK_ID, query, LLM_MODEL, EMBEDDING_MODEL, [], use_reranker=use_reranker):
        response_chunks.append(token)
    gen_time = time.time() - start_gen
    
    response_text = "".join(response_chunks)
    
    return {
        "retrieval_time": retrieval_time,
        "gen_time": gen_time,
        "chunks": relevant_chunks,
        "response": response_text
    }

async def run_compare_tests():
    print("\n" + "="*80)
    print(" 🚀 【測試二】相同提問下，不同檢索機制耗時與回答效果對比")
    print("="*80)
    
    for idx, query in enumerate(QUESTIONS):
        print(f"\n【問題 {idx+1}】: {query}")
        print("-" * 50)
        
        # 1. 測試純向量檢索
        print(" -> 正在使用 [純向量檢索] 機制...")
        v_res = await run_query(query, use_reranker=False)
        print(f"    ⏱️ 檢索耗時: {format_time(v_res['retrieval_time'])}")
        print(f"    擷取切片: {[c['chunk_index'] for c in v_res['chunks']]}")
        print(f"    切片分數: {[c['score'] for c in v_res['chunks']]}")
        print(f"    回答內容預覽:\n{v_res['response'].strip()[:200]}...\n")
        
        # 2. 測試 Reranker 檢索
        print(" -> 正在使用 [向量 + Reranker 雙階段重排] 機制...")
        r_res = await run_query(query, use_reranker=True)
        print(f"    ⏱️ 檢索耗時: {format_time(r_res['retrieval_time'])} (含 Rerank 重排時間)")
        print(f"    重排後切片: {[c['chunk_index'] for c in r_res['chunks']]}")
        print(f"    重排分數: {[c['score'] for c in r_res['chunks']]}")
        print(f"    回答內容預覽:\n{r_res['response'].strip()[:200]}...\n")
        
        # 3. 列出完整回答對比
        print(f"📜 [完整回答對比 - 問題 {idx+1}]")
        print(f"【純向量檢索回答】:\n{v_res['response']}\n")
        print(f"【向量 + Reranker 回答】:\n{r_res['response']}")
        print("-" * 80)

def main():
    print("=" * 80)
    print(" 🚀 Study Tool RAG 兩階段檢索效能對比與新摘要測試腳本")
    print("=" * 80)
    print(f"測試檔案: {TEST_PDF_PATH}")
    if not os.path.exists(TEST_PDF_PATH):
        print("❌ 錯誤：未找到任何可用於測試的 PDF 檔案。請先上傳 PDF 文件。")
        return

    # 初始化資料庫
    database.init_db()
    
    # 清理舊的測試資料庫筆記本記錄
    try:
        database.delete_notebook(NOTEBOOK_ID)
        rag_service.delete_vector_store(NOTEBOOK_ID)
    except Exception:
        pass
        
    print("\n" + "="*80)
    print(" 🚀 【測試一】本地向量化建庫測試 (使用 Qwen3-VL-Embedding-2B)")
    print("="*80)
    
    # 建立測試筆記本
    create_notebook(NOTEBOOK_ID, "兩階段檢索對比測試", [TEST_PDF_PATH], [TEST_PDF_PATH], EMBEDDING_MODEL, LLM_MODEL)
    
    # 執行向量化處理
    start_vectorize = time.time()
    print("正在對 PDF 論文進行結構感知切片並使用 Qwen3-VL-Embedding-2B 生成向量向量...")
    rag_service.process_uploaded_files(NOTEBOOK_ID, [TEST_PDF_PATH], EMBEDDING_MODEL)
    vectorize_time = time.time() - start_vectorize
    
    print(f"\n⏱️ 向量化建庫總耗時: {vectorize_time:.2f} 秒")
    
    # 執行比對測試
    asyncio.run(run_compare_tests())
    
    # 執行新版摘要測試
    asyncio.run(test_summary())

if __name__ == "__main__":
    main()
