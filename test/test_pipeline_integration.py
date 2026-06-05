"""
RAG 完整管道集成測試腳本 (test_pipeline_integration.py)

本檔案的功用：
驗證 Study Tool 的 PDF 處理與向量化管道是否正常工作。
測試步驟包含：
1. 動態建立一個極小且合法的 1 頁 PDF 測試檔。
2. 調用 `rag_service.parse_pdf_with_marker` 進行高品質 PDF 結構解析與文字提取（測試 Marker 與 Surya）。
3. 使用 `rag_service.structure_aware_chunk` 進行結構感知切片，生成 Markdown 分割塊。
4. 調用 `rag_service.generate_embeddings` 使用 Jina CLIP 本地嵌入模型（jinaai/jina-clip-v2）產生向量。
5. 驗證產生的向量維度 (1, 1024) 與 tokens 計算，確認整體 Pipeline 可成功運行。
"""

import sys
import os
import shutil

# 解決 Windows 控制台下輸出 Unicode 字符時可能出現的 CP950 編碼報錯問題
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 將專案根目錄加入路徑以導入 rag_service
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import rag_service

# 如果在 Windows 下則強制停用 GPU 以免不支援 Blackwell 架構崩潰，Linux (WSL) 則開放 GPU
if os.name == "nt":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

TEST_PDF_PATH = "test_temp_dummy.pdf"

def create_dummy_pdf(filename):
    """建立一個極小且完全合法的 1 頁 PDF 檔案用於快速測試"""
    # 簡易 PDF 格式二進位結構
    pdf_content = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 5 0 R >> >> /MediaBox [0 0 595 842] /Contents 4 0 R >>\nendobj\n"
        b"4 0 obj\n<< /Length 46 >>\nstream\n"
        b"BT\n/F1 12 Tf\n72 712 Td\n(Hello World from Marker Test) Tj\nET\n"
        b"endstream\nendobj\n"
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        b"xref\n0 6\n0000000000 65535 f\n0000000009 00000 n\n0000000058 00000 n\n0000000115 00000 n\n0000000244 00000 n\n0000000341 00000 n\n"
        b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n412\n%%EOF"
    )
    with open(filename, "wb") as f:
        f.write(pdf_content)

def main():
    print("=" * 60)
    print("▶ 開始執行 RAG 管道整合測試 (Marker + Chunk + Qwen3 Embedding)")
    print("=" * 60)

    # 1. 建立測試 PDF
    print("\n[步驟 1/4] 正在動態建立微型測試 PDF...")
    try:
        create_dummy_pdf(TEST_PDF_PATH)
        print(f"  成功建立測試 PDF: {TEST_PDF_PATH} ({os.path.getsize(TEST_PDF_PATH)} bytes)")
    except Exception as e:
        print(f"  ❌ 建立測試 PDF 失敗: {e}")
        return False

    # 2. 測試 Marker PDF 解析
    print("\n[步驟 2/4] 測試 Marker PDF 解析...")
    parsed_result = None
    try:
        # 使用一個虛擬 notebook_id 記錄日誌
        parsed_result = rag_service.parse_pdf_with_marker(TEST_PDF_PATH, notebook_id="pipeline-test-nb")
        markdown_text = parsed_result.get("markdown", "")
        images = parsed_result.get("images", {})
        print("  ✅ Marker 解析成功！")
        print(f"  擷取的 Markdown 長度: {len(markdown_text)}")
        print(f"  擷取的圖片數量: {len(images)}")
        print(f"  Markdown 內容預覽:\n------------------\n{markdown_text.strip()}\n------------------")
        
        if not markdown_text:
            print("  ❌ 警告: 擷取到的 Markdown 內容為空。")
            return False
    except Exception as e:
        print(f"  ❌ Marker 解析失敗，錯誤資訊: {e}")
        return False

    # 3. 測試結構感知切片
    print("\n[步驟 3/4] 測試結構感知切片...")
    chunks = None
    try:
        chunks = rag_service.structure_aware_chunk(markdown_text, images)
        print(f"  ✅ 結構感知切片成功！切片數量: {len(chunks)}")
        for i, chunk in enumerate(chunks):
            print(f"    - Chunk {i+1} (Type: {chunk.get('chunk_type', 'text')}): {len(chunk.get('text', ''))} characters")
            
        if not chunks:
            print("  ❌ 警告: 未生成任何切片。")
            return False
    except Exception as e:
        print(f"  ❌ 結構感知切片失敗，錯誤資訊: {e}")
        return False

    # 4. 測試 Jina CLIP 本地嵌入生成
    print("\n[步驟 4/4] 測試本地 Jina CLIP 嵌入向量生成...")
    try:
        print("  正在加載 jinaai/jina-clip-v2 模型，首次加載可能需要 15-30 秒...")
        emb, tokens = rag_service.generate_embeddings(chunks, "jinaai/jina-clip-v2")
        print("  ✅ Jina CLIP 向量生成成功！")
        print(f"  嵌入向量維度 (維度應為 1024): {emb.shape}")
        print(f"  消耗的 Tokens 數: {tokens}")
        
        # 驗證輸出維度
        expected_dim = 1024
        if len(emb.shape) == 2 and emb.shape[1] == expected_dim:
            print(f"\n🎉 恭喜！整個 RAG 處理管道測試成功運行，向量維度完全符合預期 ({emb.shape[0]} x {expected_dim})！")
            return True
        else:
            print(f"  ❌ 向量維度與預期不符！預期為 (*, {expected_dim})，實際為 {emb.shape}")
            return False
    except Exception as e:
        print(f"  ❌ 向量生成失敗，錯誤資訊: {e}")
        return False
    finally:
        # 清理產生的臨時檔案
        if os.path.exists(TEST_PDF_PATH):
            os.remove(TEST_PDF_PATH)
        # 清理可能產生的 marker 輸出目錄
        temp_dir = TEST_PDF_PATH.replace(".pdf", "")
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
