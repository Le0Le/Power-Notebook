import sys
import os
import time
import asyncio
import gc
import shutil
import json
import sqlite3
from datetime import datetime, timezone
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

# 測試模型清單
TEST_EMBEDDINGS = ["gemini-embedding-2", "jinaai/jina-clip-v2", "qwen3-vl-embedding"]
TEST_LLMS = [
    "gemini-2.5-flash",
    "mistral-large-latest",
    "mistral-small-latest",
    "pixtral-12b-latest",
    "qwen3.5:2b",
    "qwen3.5:9b"
]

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

def clone_notebook_record(src_id, dst_id, dst_llm_model):
    """在 SQLite 中高速拷貝筆記本紀錄，達到物理級別隔離但免重複建庫"""
    conn = database._get_connection()
    row = conn.execute("SELECT * FROM notebooks WHERE id = ?", (src_id,)).fetchone()
    if row:
        now = datetime.now(timezone.utc).isoformat()
        conn.execute("""
            INSERT OR REPLACE INTO notebooks 
            (id, title, files, uploaded_files, created_at, updated_at, embedding_model, llm_model, summary, vector_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            dst_id, 
            f"評估測試-{dst_llm_model}", 
            row["files"], 
            row["uploaded_files"], 
            now, 
            now, 
            row["embedding_model"], 
            dst_llm_model, 
            "", # 摘要重設
            "completed" # 標記向量化已完成
        ))
        conn.commit()
        return True
    return False

async def main():
    print("=" * 80)
    print(" 🚀 Study Tool 全模型組合（18 種搭配）極速隔離評估測試程式")
    print(f" 📄 測試 PDF 檔案: {TEST_PDF_PATH}")
    print("=" * 80)

    if not os.path.exists(TEST_PDF_PATH):
        print("❌ 錯誤：未找到任何可用於測試的 PDF 檔案！")
        return

    database.init_db()

    # 1. 建立 3 個 Embedding 模型的「建庫範本」以大幅縮短 Marker 影像切片重複開銷
    template_ids = {}
    print("\n⏳ [步驟一] 建立 Embedding 基礎向量範本中...")
    
    for emb_model in TEST_EMBEDDINGS:
        safe_emb_name = emb_model.replace(":", "-").replace("/", "-")
        template_id = f"template-nb-{safe_emb_name}"
        template_ids[emb_model] = template_id
        
        # 清理舊的範本
        try:
            database.delete_notebook(template_id)
            rag_service.delete_vector_store(template_id)
        except Exception:
            pass
            
        print(f"  -> 正在為 [{emb_model}] 建立向量建庫範本 (第一次載入)...")
        database.create_notebook(
            template_id,
            f"範本-{emb_model}",
            [TEST_PDF_PATH],
            [os.path.basename(TEST_PDF_PATH)],
            emb_model,
            "gemini-2.5-flash" # 佔位用
        )
        
        t_start = time.time()
        # 執行完整的結構解析與向量化
        rag_service.process_uploaded_files(template_id, [TEST_PDF_PATH], emb_model)
        elapsed = time.time() - t_start
        print(f"  ✓ 範本建立完成，耗時: {elapsed:.2f} 秒\n")
        clean_pytorch_memory()

    # 2. 開始排列組合測試（18 個組合）
    results = []
    comb_counter = 1

    for emb_model in TEST_EMBEDDINGS:
        template_id = template_ids[emb_model]
        safe_emb_name = emb_model.replace(":", "-").replace("/", "-")
        
        for llm_model in TEST_LLMS:
            safe_llm_name = llm_model.replace(":", "-").replace(".", "-")
            comb_id = f"comb-nb-{safe_emb_name}-{safe_llm_name}"
            
            print("\n" + "-" * 80)
            print(f" 🧪 [組合 {comb_counter}/18] 評估: Embedding: {emb_model} ✕ LLM: {llm_model}")
            print(f" 📂 組合筆記本 ID: {comb_id}")
            print("-" * 80)
            
            # 清理舊的同名筆記本
            try:
                database.delete_notebook(comb_id)
                rag_service.delete_vector_store(comb_id)
            except Exception:
                pass
                
            # A. 物理級拷貝向量庫與資料庫紀錄 (只需幾毫秒，不重複跑 Marker 與 Embeddings 計算)
            t_start = time.time()
            # 拷貝資料庫紀錄
            clone_notebook_record(template_id, comb_id, llm_model)
            # 拷貝向量快取資料夾
            src_dir = os.path.join(project_dir, "vector_store", template_id)
            dst_dir = os.path.join(project_dir, "vector_store", comb_id)
            shutil.copytree(src_dir, dst_dir)
            copy_time = time.time() - t_start
            print(f"  ✓ [快取拷貝優化] 資料夾與資料庫複製完成，用時: {copy_time * 1000:.2f} ms")

            # B. 摘要測試
            print("  ⏳ [1] 正在生成學術摘要...")
            t_start = time.time()
            summary_text = ""
            try:
                async for token in llm_service.stream_summary(comb_id, llm_model, emb_model):
                    print(token, end="", flush=True)
                    summary_text += token
                sum_time = time.time() - t_start
                print(f"\n  ✓ 摘要完成，耗時: {sum_time:.2f} 秒")
            except Exception as e:
                sum_time = 0
                summary_text = f"❌ 摘要生成失敗: {e}"
                print(f"\n  {summary_text}")

            # C. 問題 1 測試 (一般問答)
            print(f"\n  ⏳ [2] 對話問題 1 (一般問答): {QUESTION_1}")
            t_start = time.time()
            q1_text = ""
            try:
                async for token in llm_service.stream_chat(
                    notebook_id=comb_id,
                    query=QUESTION_1,
                    llm_model=llm_model,
                    embedding_model=emb_model,
                    chat_history=[],
                    use_reranker=True
                ):
                    print(token, end="", flush=True)
                    q1_text += token
                q1_time = time.time() - t_start
                print(f"\n  ✓ 問題 1 完成，耗時: {q1_time:.2f} 秒")
            except Exception as e:
                q1_time = 0
                q1_text = f"❌ 對話失敗: {e}"
                print(f"\n  {q1_text}")

            # D. 問題 2 測試 (多模態圖表問答)
            print(f"\n  ⏳ [3] 對話問題 2 (多模態圖表問答): {QUESTION_2}")
            t_start = time.time()
            q2_text = ""
            try:
                async for token in llm_service.stream_chat(
                    notebook_id=comb_id,
                    query=QUESTION_2,
                    llm_model=llm_model,
                    embedding_model=emb_model,
                    chat_history=[],
                    use_reranker=True
                ):
                    print(token, end="", flush=True)
                    q2_text += token
                q2_time = time.time() - t_start
                print(f"\n  ✓ 問題 2 完成，耗時: {q2_time:.2f} 秒")
            except Exception as e:
                q2_time = 0
                q2_text = f"❌ 對話失敗: {e}"
                print(f"\n  {q2_text}")

            # 儲存結果
            results.append({
                "embedding": emb_model,
                "llm": llm_model,
                "copy_time_ms": copy_time * 1000,
                "summary_time": sum_time,
                "summary_preview": summary_text[:150] + "...",
                "q1_time": q1_time,
                "q1_response": q1_text,
                "q2_time": q2_time,
                "q2_response": q2_text
            })

            clean_pytorch_memory()
            comb_counter += 1

    # 3. 輸出總評估報告 Markdown
    report_path = os.path.join(project_dir, "test", "test_all_combinations_eval_report.md")
    print(f"\n📝 所有測試結束！正在產生 18 種全模型組合對比報告，路徑為: {report_path}")
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 🧪 RAG 全模型組合（18 種搭配）綜合評估報告\n\n")
        f.write(f"- **測試時間**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- **測試 PDF 論文**: `{os.path.basename(TEST_PDF_PATH)}`\n\n")
        
        f.write("本測試已落實**筆記本物理隔離與對話歷史獨立**。為了避免重複 18 次漫長的 PDF 解析與向量生成，本腳本實作了「**向量資料庫與快取直接拷貝優化**」，每個 Embedding 僅在範本建庫階段向量化一次，後續組合皆為極速複製，大大優化了資源開銷。\n\n")
        
        # A. 效能矩陣
        f.write("## 📊 效能指標對比矩陣\n\n")
        f.write("| 組合編號 | Embedding 模型 | LLM 模型 | 拷貝複製時間 | 摘要生成時間 | Q1 耗時 (一般) | Q2 耗時 (圖表) |\n")
        f.write("| :---: | :--- | :--- | :---: | :---: | :---: | :---: |\n")
        for i, r in enumerate(results):
            f.write(f"| **{i+1}** | `{r['embedding']}` | **{r['llm']}** | {r['copy_time_ms']:.2f} ms | {r['summary_time']:.2f} s | {r['q1_time']:.2f} s | {r['q2_time']:.2f} s |\n")
        
        f.write("\n---\n\n")
        
        # B. 詳細結果
        f.write("## 📜 各組合詳細回覆對比\n\n")
        for i, r in enumerate(results):
            f.write(f"### 🤖 組合 {i+1}: Embedding `{r['embedding']}` ✕ LLM `{r['llm']}`\n\n")
            f.write(f"- **快取複製時間**: {r['copy_time_ms']:.2f} ms\n")
            f.write(f"- **摘要耗時**: {r['summary_time']:.2f} s\n")
            f.write(f"- **Q1 一般問答耗時**: {r['q1_time']:.2f} s\n")
            f.write(f"- **Q2 圖表問答耗時**: {r['q2_time']:.2f} s\n\n")
            
            f.write(f"#### 1. 摘要預覽\n```markdown\n{r['summary_preview']}\n```\n\n")
            f.write(f"#### 2. 問題一 ({QUESTION_1}) 回答\n> {r['q1_response'].strip()}\n\n")
            f.write(f"#### 3. 問題二 ({QUESTION_2}) 回答\n> {r['q2_response'].strip()}\n\n")
            f.write("---\n\n")

    print("\n" + "=" * 80)
    print(" 🎉 18 種組合評估完成！")
    print(f" 📄 報告已存入: {report_path}")
    print("=" * 80)

if __name__ == "__main__":
    asyncio.run(main())
