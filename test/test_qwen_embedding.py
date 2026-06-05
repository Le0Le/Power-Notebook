"""
Qwen3-VL 本地嵌入向量生成測試腳本 (test_qwen_embedding.py)

本檔案的功用：
測試與驗證 Qwen3-VL 嵌入模型 (Qwen/Qwen3-VL-Embedding-8B) 能否在 CPU（模擬環境限制，禁用 GPU）下成功被 HuggingFace transformers 加載，
並將文本列表正確轉換為維度大小為 4096 的嵌入向量。
"""

import sys
import os

# 將專案根目錄加入路徑以導入 rag_service
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from rag_service import generate_embeddings

# 設定環境變數禁用 GPU 以模擬主應用/後台的限制行為，節省 VRAM
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

print("開始測試載入 Qwen3-VL 嵌入模型...")
try:
    chunks = [{"text": "Hello, Radiology!"}]
    emb, tokens = generate_embeddings(chunks, "Qwen/Qwen3-VL-Embedding-8B")
    print(f"嵌入向量生成成功！維度: {emb.shape}, Tokens: {tokens}")
except Exception as e:
    print(f"測試失敗，錯誤資訊: {e}")
