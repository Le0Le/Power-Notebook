"""
後台監控儀表板 — 獨立 FastAPI 應用，運行在 Port 8001。
提供切片可視化、RAG 檢索追蹤、GPU 監控、日誌串流、模型狀態等功能。
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OPENCV_OPENCL_DEVICE"] = "disabled"
try:
    import cv2
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(0)
except ImportError:
    pass

import re
import json
import subprocess
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

import database
import rag_service

# 設定日誌
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

LOGS_DIR = "logs"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """應用程式生命週期管理"""
    load_dotenv(".env")
    database.init_db()
    logger.info("後台監控儀表板已啟動")
    yield

app = FastAPI(title="Study Tool 後台監控", lifespan=lifespan)

# CORS 中介軟體
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# 掛載靜態檔案與模板
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
templates = Jinja2Templates(directory="templates")


# ========== 頁面渲染 ==========

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(name="admin.html", request=request)


# ========== 筆記本 API ==========

@app.get("/api/notebooks")
async def list_notebooks():
    """列出所有筆記本"""
    notebooks = database.get_all_notebooks()
    return JSONResponse(content=notebooks)


# ========== 切片資料 API ==========

@app.get("/api/notebooks/{notebook_id}/chunks")
async def get_chunks(notebook_id: str):
    """取得指定筆記本的所有切片資料（含結構化元資料）"""
    store = rag_service.load_vector_store(notebook_id)
    if store is None:
        return JSONResponse(content={"error": "找不到該筆記本的向量資料"}, status_code=404)

    chunks_raw, embeddings = store
    chunks = []
    for i, c in enumerate(chunks_raw):
        text = c.get("text", "")
        has_image = c.get("has_image", False) or (c.get("image_base64") and len(c.get("image_base64", "")) > 0)
        chunks.append({
            "index": i,
            "text": text,
            "chunk_type": c.get("chunk_type", "text"),
            "section_hierarchy": c.get("section_hierarchy", []),
            "heading": c.get("heading", ""),
            "has_image": bool(has_image),
            "image_base64": c.get("image_base64") if has_image else None,
            "image_ext": c.get("image_ext", "png") if has_image else None,
            "char_count": c.get("char_count", len(text)),
        })

    # 統計各類型的數量
    type_counts = {}
    for c in chunks:
        t = c["chunk_type"]
        type_counts[t] = type_counts.get(t, 0) + 1

    return JSONResponse(content={
        "notebook_id": notebook_id,
        "total_chunks": len(chunks),
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        "type_counts": type_counts,
        "chunks": chunks,
    })


# ========== RAG 模擬查詢 ==========

class RagSimulateRequest(BaseModel):
    notebook_id: str
    query: str
    embedding_model: str = "gemini-embedding-2"
    top_k: int = 5

@app.post("/api/rag/simulate")
async def rag_simulate(req: RagSimulateRequest):
    """模擬 RAG 查詢，回傳命中的切片與相似度分數"""
    try:
        if req.notebook_id == "all":
            notebooks = database.get_all_notebooks()
            all_results = []
            for nb in notebooks:
                nb_id = nb["id"]
                nb_title = nb["title"]
                try:
                    results = rag_service.search_similar(
                        query=req.query,
                        notebook_id=nb_id,
                        embedding_model=req.embedding_model,
                        top_k=req.top_k,
                        return_scores=True,
                    )
                    for r in results:
                        all_results.append({
                            "notebook_id": nb_id,
                            "notebook_title": nb_title,
                            "chunk_index": r.get("chunk_index", -1),
                            "score": r.get("score", 0),
                            "text": r.get("text", ""),
                            "has_image": bool(r.get("image_base64")),
                        })
                except Exception as e:
                    logger.warning(f"搜尋筆記本 {nb_title} 失敗：{e}")
            
            # 按分數排序並取前 K 個
            all_results.sort(key=lambda x: x["score"], reverse=True)
            cleaned = all_results[:req.top_k]
        else:
            notebook = database.get_notebook(req.notebook_id)
            nb_title = notebook["title"] if notebook else "未知"
            results = rag_service.search_similar(
                query=req.query,
                notebook_id=req.notebook_id,
                embedding_model=req.embedding_model,
                top_k=req.top_k,
                return_scores=True,
            )
            cleaned = []
            for r in results:
                item = {
                    "notebook_id": req.notebook_id,
                    "notebook_title": nb_title,
                    "chunk_index": r.get("chunk_index", -1),
                    "score": r.get("score", 0),
                    "text": r.get("text", ""),
                    "has_image": bool(r.get("image_base64")),
                }
                cleaned.append(item)

        return JSONResponse(content={
            "query": req.query,
            "notebook_id": req.notebook_id,
            "embedding_model": req.embedding_model,
            "results": cleaned,
        })
    except Exception as e:
        logger.error(f"RAG 模擬查詢失敗：{e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)


# ========== GPU 監控 ==========

@app.get("/api/system/gpu")
async def system_gpu():
    """取得 GPU、CPU、記憶體使用資訊"""
    import psutil

    # CPU 與記憶體
    cpu_percent = psutil.cpu_percent(interval=0.5)
    ram = psutil.virtual_memory()

    result = {
        "cpu_percent": cpu_percent,
        "ram_used_gb": round(ram.used / (1024**3), 1),
        "ram_total_gb": round(ram.total / (1024**3), 1),
        "gpu": None,
    }

    # GPU 資訊
    try:
        proc = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().split(",")]
            if len(parts) >= 7:
                result["gpu"] = {
                    "gpu_name": parts[0],
                    "gpu_utilization": int(parts[1]) if parts[1].isdigit() else 0,
                    "memory_used_mb": int(parts[2]) if parts[2].isdigit() else 0,
                    "memory_total_mb": int(parts[3]) if parts[3].isdigit() else 0,
                    "temperature_c": int(parts[4]) if parts[4].isdigit() else 0,
                    "power_draw_w": float(parts[5]) if parts[5].replace(".", "").isdigit() else 0,
                    "power_limit_w": float(parts[6]) if parts[6].replace(".", "").isdigit() else 0,
                }
    except Exception as e:
        logger.warning(f"無法取得 GPU 資訊：{e}")

    return JSONResponse(content=result)


# ========== Ollama 模型狀態 ==========

@app.get("/api/system/models")
async def system_models():
    """取得 Ollama 已安裝與已載入的模型"""
    import requests as req_lib
    from ollama_helper import get_ollama_base_url
    result = {"status": "offline", "installed": [], "loaded": []}
    base_url = get_ollama_base_url()

    try:
        # 已安裝模型
        r = req_lib.get(f"{base_url}/api/tags", timeout=2)
        if r.status_code == 200:
            result["status"] = "online"
            for m in r.json().get("models", []):
                result["installed"].append({
                    "name": m.get("name", ""),
                    "size": m.get("size", 0),
                    "parameter_size": m.get("details", {}).get("parameter_size", ""),
                    "quantization": m.get("details", {}).get("quantization_level", ""),
                })

        # 已載入模型（正在使用 VRAM）
        r2 = req_lib.get(f"{base_url}/api/ps", timeout=2)
        if r2.status_code == 200:
            for m in r2.json().get("models", []):
                result["loaded"].append({
                    "name": m.get("name", ""),
                    "size": m.get("size", 0),
                    "size_vram": m.get("size_vram", 0),
                    "expires_at": m.get("expires_at", ""),
                })
    except Exception as e:
        logger.warning(f"無法連接 Ollama：{e}")

    return JSONResponse(content=result)


# ========== 日誌 API ==========

@app.get("/api/logs/{notebook_id}")
async def get_logs(notebook_id: str):
    """取得指定筆記本的日誌"""
    log_path = os.path.join(LOGS_DIR, f"{notebook_id}.log")
    if not os.path.exists(log_path):
        return JSONResponse(content=[])

    entries = []
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # 解析格式: [YYYY-MM-DD HH:MM:SS] [LEVEL] - message
                match = re.match(r"\[(.+?)\]\s+\[(.+?)\]\s+-\s+(.*)", line)
                if match:
                    entries.append({
                        "timestamp": match.group(1),
                        "level": match.group(2),
                        "message": match.group(3),
                    })
                else:
                    entries.append({"timestamp": "", "level": "INFO", "message": line})
    except Exception as e:
        logger.error(f"讀取日誌失敗：{e}")

    return JSONResponse(content=entries)


# ========== 模型使用統計 ==========

@app.get("/api/models/stats")
async def model_stats():
    """取得模型使用統計"""
    stats = database.get_model_stats()
    return JSONResponse(content=stats)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
