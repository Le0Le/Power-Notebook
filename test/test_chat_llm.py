"""
LLM 對話與 RAG 檢索串流測試腳本 (test_chat_llm.py)

本檔案的功用：
測試 llm_service 中的 stream_chat 函數。
驗證當用戶提問時，RAG 能否成功檢索向量庫，並以串流（async generator）形式輸出本地模型（預設 qwen3.5:9b）的回答。
"""

import sys
import os

# 將專案根目錄加入路徑以導入 llm_service 和 database
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import asyncio
from llm_service import stream_chat
from database import init_db

async def test():
    # 初始化資料庫
    init_db()
    
    # 測試的 notebook id（必須是在 database 中已存在的筆記本且具有已建立的向量庫）
    nb_id = "4baac70f-0313-45d5-a220-38bdea05b4a8"
    query = "請用一句話說明什麼是 Radiology？"
    
    # 測試本地 model
    model = "qwen3.5:9b"
    print(f"--- 測試呼叫模型: {model} ---")
    try:
        chunks = []
        async for token in stream_chat(
            notebook_id=nb_id,
            query=query,
            llm_model=model,
            embedding_model="Qwen/Qwen3-VL-Embedding-8B",
            chat_history=[]
        ):
            chunks.append(token)
            print(token, end="", flush=True)
        print("\n\n測試成功！")
    except Exception as e:
        print(f"\n測試失敗！錯誤資訊: {e}")

if __name__ == "__main__":
    asyncio.run(test())
