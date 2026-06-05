import sys
import os
import asyncio
from dotenv import load_dotenv

# 解決 Unicode 輸出問題
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 載入 env
load_dotenv()

# 加入路徑
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import rag_service
import llm_service
import database

NOTEBOOK_ID = "reranker-compare-test-notebook"
EMBEDDING_MODEL = "qwen3-vl-embedding"
LLM_MODEL = "pixtral-12b-latest"

async def main():
    print("=" * 80)
    print(" 🚀 Pixtral AI RAG 多模態視覺看圖問答測試 (pixtral-12b-latest)")
    print("=" * 80)
    
    # 檢查 API key
    mistral_key = os.environ.get("MISTRAL_API_KEY") or os.environ.get("ministral") or os.environ.get("mistral")
    if not mistral_key:
        print("❌ 錯誤：未在 .env 中找到 ministral 或 MISTRAL_API_KEY 金鑰，請先設定它！")
        return
        
    # 確保資料庫有記錄
    notebook = database.get_notebook(NOTEBOOK_ID)
    if not notebook:
        print("❌ 錯誤：找不到測試筆記本，請先執行 test_adaptive_rag.py 或 test_reranker_compare.py 以生成向量！")
        return

    # 我們詢問一個涉及圖表的問題，強制引導檢索包含圖片的切片
    query = "請根據論文中檢索到的圖表（Figure 1 或 Figure 2），簡短描述其展示的 Atlas 架構或多尺度注意力（Multi-Scale Attention）模態交互的視覺細節。"
    print(f"詢問問題: {query}")
    print("-" * 50)
    
    # 步驟 1：檢索切片並檢查是否包含圖片
    print("正在檢索相關切片...")
    chunks = rag_service.search_similar(
        query=query,
        notebook_id=NOTEBOOK_ID,
        embedding_model=EMBEDDING_MODEL,
        top_k=8,
        use_reranker=True,
        return_scores=True
    )
    
    has_image_chunk = False
    for c in chunks:
        if c.get("has_image"):
            has_image_chunk = True
            print(f"✓ 成功檢索到含圖片的切片！Chunk #{c['chunk_index']}，圖片長度: {len(c.get('image_base64', ''))} bytes")
            break
            
    if not has_image_chunk:
        print("⚠️ 警告：檢索到的前 8 個切片中沒有包含圖片，將使用純文字進行問答。")
        
    # 步驟 2：執行 stream_chat 並傳送至 pixtral-12b-latest
    print("\n[開始發送 RAG 串流對話請求至 Pixtral (多模態)...]")
    response_text = ""
    try:
        async for token in llm_service.stream_chat(
            notebook_id=NOTEBOOK_ID,
            query=query,
            llm_model=LLM_MODEL,
            embedding_model=EMBEDDING_MODEL,
            chat_history=[],
            use_reranker=True
        ):
            print(token, end="", flush=True)
            response_text += token
        print("\n\n✓ 測試成功！Pixtral 多模態 RAG 回答完成。")
    except Exception as e:
        print(f"\n❌ 測試失敗，錯誤：{e}")

if __name__ == "__main__":
    asyncio.run(main())
