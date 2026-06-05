import sys
import os
import time
import asyncio
import gc
import json
from dotenv import load_dotenv

# 解決 Unicode 輸出問題
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 載入 env
load_dotenv()

# 加入路徑
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import database
import rag_service
import llm_service

# 測試設定
MODEL_CONFIGS = {
    "gemini-3.5-flash": {"emb": "gemini-embedding-2"},
    "mistral-large-latest": {"emb": "gemini-embedding-2"},
    "pixtral-12b-latest": {"emb": "gemini-embedding-2"},
    "qwen3.5:2b": {"emb": "qwen3-vl-embedding"},
    "qwen3.5:9b": {"emb": "qwen3-vl-embedding"}
}
TEST_MODELS = list(MODEL_CONFIGS.keys())


# 獲取測試 PDF 路徑
project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEST_PDF_PATH = os.path.join(project_dir, "teest", "Multi-Scale Attention.pdf")

if not os.path.exists(TEST_PDF_PATH):
    # 若 teest/ 下無檔案，嘗試從 uploads/ 下載一個 PDF
    uploads_dir = os.path.join(project_dir, "uploads")
    if os.path.exists(uploads_dir):
        pdfs = [f for f in os.listdir(uploads_dir) if f.endswith(".pdf")]
        if pdfs:
            TEST_PDF_PATH = os.path.join(uploads_dir, pdfs[0])

# 定義要詢問的兩個問題
QUESTION_1 = "這篇論文的核心貢獻與研究背景是什麼？"
QUESTION_2 = "請根據論文中檢索到的圖表（Figure 1 或 Figure 2），簡短描述其展示的 Atlas 架構或多尺度注意力（Multi-Scale Attention）模態交互的視覺細節。"

def clean_pytorch_memory():
    """清理 Python 進程與 GPU 的記憶體，防範多模型測試 OOM"""
    rag_service._qwen_embedding_model = None
    rag_service._qwen_reranker_model = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

async def test_model_pipeline(model_name):
    embedding_model = MODEL_CONFIGS[model_name]["emb"]
    # 建立唯一的筆記本 ID，確保各模型隔離，不共享歷史紀錄
    notebook_id = f"eval-nb-{model_name.replace(':', '-').replace('.', '-')}"
    print("\n" + "=" * 80)
    print(f" 🚀 正在為模型 [{model_name}] 進行獨立評估測試...")
    print(f" 📂 獨立筆記本 ID: {notebook_id} (Embedding: {embedding_model})")
    print("=" * 80)

    # 1. 初始化資料庫並清理舊資料
    database.init_db()
    try:
        database.delete_notebook(notebook_id)
        rag_service.delete_vector_store(notebook_id)
    except Exception:
        pass

    # 2. 建立新筆記本
    database.create_notebook(
        notebook_id, 
        f"評估測試-{model_name}", 
        [TEST_PDF_PATH], 
        [os.path.basename(TEST_PDF_PATH)], 
        embedding_model, 
        model_name
    )

    # 3. 進行結構感知向量化
    print(f" ⏳ [第一步] 正在進行 PDF 影像切片與 [{embedding_model}] 向量建庫...")
    t_start = time.time()
    rag_service.process_uploaded_files(notebook_id, [TEST_PDF_PATH], embedding_model)
    vec_time = time.time() - t_start
    print(f" ✓ 向量建庫完成，耗時: {vec_time:.2f} 秒")

    # 4. 進行學術摘要測試
    print(f" ⏳ [第二步] 正在生成新版學術摘要...")
    t_start = time.time()
    summary_text = ""
    try:
        async for token in llm_service.stream_summary(notebook_id, model_name, embedding_model):
            print(token, end="", flush=True)
            summary_text += token
        sum_time = time.time() - t_start
        print(f"\n ✓ 摘要生成完成，耗時: {sum_time:.2f} 秒")
    except Exception as e:
        sum_time = 0
        summary_text = f"❌ 摘要生成失敗: {e}"
        print(f"\n {summary_text}")

    # 5. 進行問題 1 測試 (一般問答)
    print(f"\n ⏳ [第三步] 正在進行對話問題 1 (一般問答): {QUESTION_1}")
    t_start = time.time()
    q1_text = ""
    try:
        async for token in llm_service.stream_chat(
            notebook_id=notebook_id,
            query=QUESTION_1,
            llm_model=model_name,
            embedding_model=embedding_model,
            chat_history=[],
            use_reranker=True
        ):
            print(token, end="", flush=True)
            q1_text += token
        q1_time = time.time() - t_start
        print(f"\n ✓ 問題 1 回答完成，耗時: {q1_time:.2f} 秒")
    except Exception as e:
        q1_time = 0
        q1_text = f"❌ 對話失敗: {e}"
        print(f"\n {q1_text}")

    # 6. 進行問題 2 測試 (多模態圖表問答)
    print(f"\n ⏳ [第四步] 正在進行對話問題 2 (多模態圖表問答): {QUESTION_2}")
    t_start = time.time()
    q2_text = ""
    try:
        async for token in llm_service.stream_chat(
            notebook_id=notebook_id,
            query=QUESTION_2,
            llm_model=model_name,
            embedding_model=embedding_model,
            chat_history=[], # 確保無歷史紀錄影響
            use_reranker=True
        ):
            print(token, end="", flush=True)
            q2_text += token
        q2_time = time.time() - t_start
        print(f"\n ✓ 問題 2 回答完成，耗時: {q2_time:.2f} 秒")
    except Exception as e:
        q2_time = 0
        q2_text = f"❌ 對話失敗: {e}"
        print(f"\n {q2_text}")

    # 清理資源
    clean_pytorch_memory()

    return {
        "model": model_name,
        "embedding": embedding_model,
        "vectorize_time": vec_time,
        "summary_time": sum_time,
        "summary_preview": summary_text[:200] + "...",
        "q1_time": q1_time,
        "q1_response": q1_text,
        "q2_time": q2_time,
        "q2_response": q2_text
    }

async def main():
    print("=" * 80)
    print(" 🚀 Study Tool 多模型摘要與多模態對話隔離評估測試程式")
    print(f" 📄 測試檔案: {TEST_PDF_PATH}")
    print("=" * 80)

    if not os.path.exists(TEST_PDF_PATH):
        print("❌ 錯誤：未找到任何可用於測試的 PDF 檔案！")
        return

    results = []
    for model_name in TEST_MODELS:
        res = await test_model_pipeline(model_name)
        results.append(res)

    # 產出 Markdown 報告
    report_path = os.path.join(project_dir, "test", "test_multimodel_eval_report.md")
    print(f"\n📝 正在產生評估報告，路徑為: {report_path}")
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 🧪 多模型摘要與 RAG 多模態對話評估報告\n\n")
        f.write(f"- **評估時間**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- **測試 PDF**: `{os.path.basename(TEST_PDF_PATH)}`\n\n")
        
        # 1. 效能對比表格
        f.write("## 📊 效能指標對比\n\n")
        f.write("| 模型名稱 | 搭配嵌入模型 | 向量化建庫時間 | 摘要生成時間 | Q1 耗時 (一般問答) | Q2 耗時 (圖表多模態) |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: |\n")
        for r in results:
            f.write(f"| **{r['model']}** | `{r['embedding']}` | {r['vectorize_time']:.2f} s | {r['summary_time']:.2f} s | {r['q1_time']:.2f} s | {r['q2_time']:.2f} s |\n")
        f.write("\n---\n\n")
        
        # 2. 各模型詳細回覆對比
        f.write("## 📜 各模型回覆細節對比\n\n")
        for r in results:
            f.write(f"### 🤖 模型: {r['model']} (嵌入模型: `{r['embedding']}`)\n\n")
            f.write(f"#### 1. 摘要預覽 (用時: {r['summary_time']:.2f} s)\n")
            f.write(f"```markdown\n{r['summary_preview']}\n```\n\n")
            f.write(f"#### 2. 問題一 ({QUESTION_1}) 回答 (用時: {r['q1_time']:.2f} s)\n")
            f.write(f"> {r['q1_response'].strip()}\n\n")
            f.write(f"#### 3. 問題二 ({QUESTION_2}) 回答 (用時: {r['q2_time']:.2f} s)\n")
            f.write(f"> {r['q2_response'].strip()}\n\n")
            f.write("---\n\n")

    print("\n" + "=" * 80)
    print(" 🎉 所有模型測試完成！")
    print(f" 📄 報告已存入: {report_path}")
    print("=" * 80)

if __name__ == "__main__":
    asyncio.run(main())
