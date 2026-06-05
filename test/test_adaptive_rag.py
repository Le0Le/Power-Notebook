import sys
import os
import time
import asyncio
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

NOTEBOOK_ID = "reranker-compare-test-notebook"
EMBEDDING_MODEL = "qwen3-vl-embedding"
LLM_MODEL = "qwen3.6:latest"

# 偵測本地可用 LLM
try:
    import requests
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

async def test_queries():
    print("\n" + "="*80)
    print(" 🚀 RAG 自適應數量控制與日誌透明化測試")
    print("="*80)
    print(f"測試 LLM 模型: {LLM_MODEL}")
    print(f"測試 Embedding 模型: {EMBEDDING_MODEL}")
    
    # 確保 notebook_id 存在於 database 中
    notebook = database.get_notebook(NOTEBOOK_ID)
    if not notebook:
        database.create_notebook(NOTEBOOK_ID, "自適應檢索測試筆記本", [], [], EMBEDDING_MODEL, LLM_MODEL)
        database.update_notebook_vector_status(NOTEBOOK_ID, "completed")
        print("建立 Placeholder 筆記本資料庫記錄。")

    # 模擬兩種提問：
    # 1. 窄主題提問：只詢問非常特定的資料集資訊，預期檢索切片將收縮 (過濾掉不相關切片)
    # 2. 廣主題提問：詢問宏觀的論文結構，預期高關聯切片多，檢索切片將維持或擴展
    queries = [
        {"q": "這篇論文中提到的 HR-IN 100 資料集是什麼？", "type": "narrow"},
        {"q": "這篇論文的方法論、核心架構、實驗對比、Pareto曲線數據與結論展望是什麼？", "type": "broad"}
    ]
    
    for q_item in queries:
        q = q_item["q"]
        q_type = q_item["type"]
        print(f"\n【測試問題 (類型: {q_type})】: {q}")
        print("-" * 50)
        
        # 呼叫帶有 return_metadata=True 的 search_similar
        chunks, meta = rag_service.search_similar(
            query=q,
            notebook_id=NOTEBOOK_ID,
            embedding_model=EMBEDDING_MODEL,
            top_k=8,
            return_scores=True,
            use_reranker=True,
            return_metadata=True
        )
        
        print(f"Reranker 是否實際啟用: {meta.get('is_reranker_active')}")
        print(f"第一階段向量召回數量: {meta.get('recall_k')}")
        print(f"過濾前重排數量: {meta.get('after_rerank_count')}")
        print(f"是否觸發斷崖式截斷: {meta.get('filtered_by_cliff')}")
        print(f"最終提供給 LLM 的切片數量: {meta.get('final_count')}")
        print(f"最終保留切片編號與得分:")
        for c in chunks:
            print(f"  - Chunk #{c['chunk_index']} (得分: {c['score']:.4f})")
        
        # 驗證過濾與自適應成效
        if q_type == "narrow":
            if len(chunks) < 8:
                print(f"🎉 窄主題自適應收縮成功！檢索數量縮減至 {len(chunks)} 個切片，成功過濾無關雜訊。")
            else:
                print(f"⚠️ 窄主題未觸發收縮，回傳了 {len(chunks)} 個切片。")
        elif q_type == "broad":
            if len(chunks) >= 8:
                print(f"🎉 廣主題自適應擴充或足量保留成功！回傳了 {len(chunks)} 個切片（最高可達 12 個），保障資訊完整度。")
            else:
                print(f"⚠️ 廣主題檢索切片數為 {len(chunks)} 個。")

        # 模擬 stream_chat 發送並驗證日誌寫入
        print("\n-> 模擬聊天串流以觸發 log_event 寫入實體日誌...")
        response_chunks = []
        async for token in llm_service.stream_chat(NOTEBOOK_ID, q, LLM_MODEL, EMBEDDING_MODEL, [], use_reranker=True):
            response_chunks.append(token)
        print("✓ 聊天完成。")

    # 最後印出 log 檔案的最後幾行來檢查日誌是否正確寫入
    log_file_path = os.path.join("logs", f"{NOTEBOOK_ID}.log")
    if os.path.exists(log_file_path):
        print("\n" + "="*80)
        print(f" 📋 檢查實體日誌檔: {log_file_path} 的最後 12 行")
        print("="*80)
        with open(log_file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            for line in lines[-12:]:
                print(line.strip())
    else:
        print(f"\n❌ 未找到日誌檔案: {log_file_path}")

def main():
    asyncio.run(test_queries())

if __name__ == "__main__":
    main()
