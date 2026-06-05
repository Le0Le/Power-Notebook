"""
FastAPI 應用程式主入口 - 定義所有 API 端點與伺服器設定。

提供以下功能：
- 筆記本的 CRUD 操作
- PDF 檔案上傳與處理
- 透過 SSE（Server-Sent Events）進行串流摘要生成與聊天
- 模型使用統計查詢
- 靜態檔案與模板渲染
"""

import os
# 僅在 Windows 下禁用 GPU，WSL2 (Linux) 啟用 GPU 以進行 RTX 5060 Ti Blackwell 加速
if os.name == "nt":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OPENCV_OPENCL_DEVICE"] = "disabled"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
try:
    import cv2
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(0)
except ImportError:
    pass

import json
import uuid
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

import database
import rag_service
import llm_service
import notebook_logger
from typing import Optional, List
from pydantic import BaseModel
from dotenv import load_dotenv, set_key

# 設定日誌
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

from dotenv import load_dotenv, set_key

# 確保必要目錄存在
UPLOADS_DIR = "./uploads"
VECTOR_STORE_DIR = "./vector_store"
ENV_FILE = ".env"

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)

# 載入 .env 變數
load_dotenv(ENV_FILE)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    應用程式生命週期管理：啟動時初始化資料庫並建立必要目錄。
    """
    # 啟動時執行
    database.init_db()
    logger.info("應用程式啟動完成：資料庫已初始化，目錄已就緒")
    yield
    # 關閉時執行（如有需要可在此加入清理邏輯）
    logger.info("應用程式正在關閉")


# 建立 FastAPI 應用程式實例
app = FastAPI(
    title="Custom NotebookLM",
    description="自製 NotebookLM - 論文閱讀輔助系統",
    version="1.0.0",
    lifespan=lifespan,
)

# 加入 CORS 中介軟體（開發環境允許所有來源）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 掛載靜態檔案目錄
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# 設定 Jinja2 模板引擎
templates = Jinja2Templates(directory="templates")


# ========== SSE 串流輔助函式 ==========


async def sse_generator(stream, on_complete=None):
    """
    將非同步生成器包裝為 SSE（Server-Sent Events）格式的串流。

    事件格式：
    - event: token - 每個生成的 token
    - event: done  - 串流結束標記

    參數:
        stream: 非同步生成器，逐個產出文字 token
        on_complete: 串流完成時的回呼函式，接收完整文字作為參數
    """
    full_text = ""
    try:
        async for token in stream:
            full_text += token
            yield f"event: token\ndata: {json.dumps({'content': token})}\n\n"
        # 串流正常結束後，執行回呼（在 yield done 之前，確保資料已儲存）
        if on_complete:
            try:
                on_complete(full_text)
            except Exception as cb_err:
                logger.error(f"SSE on_complete 回呼錯誤：{cb_err}")
        yield f"event: done\ndata: {json.dumps({'full_content': full_text})}\n\n"
    except Exception as e:
        logger.error(f"SSE 串流發生錯誤：{e}")
        # 即使串流出錯，若已有部分文字也嘗試儲存
        if on_complete and full_text:
            try:
                on_complete(full_text)
            except Exception as cb_err:
                logger.error(f"SSE on_complete 回呼錯誤（錯誤恢復）：{cb_err}")
        yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"


# ========== 頁面路由 ==========


@app.get("/")
async def index(request: Request):
    """
    渲染首頁模板。
    """
    return templates.TemplateResponse(name="index.html", request=request)


# ========== 設定 API ==========

class SettingsInput(BaseModel):
    gemini_api_key: Optional[str] = None
    mistral_api_key: Optional[str] = None

@app.get("/api/settings")
def get_settings():
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    mistral_key = os.environ.get("MISTRAL_API_KEY") or os.environ.get("ministral") or os.environ.get("mistral", "")
    return {
        "has_gemini_api_key": bool(gemini_key),
        "gemini_api_key": gemini_key,
        "has_mistral_api_key": bool(mistral_key),
        "mistral_api_key": mistral_key
    }

@app.post("/api/settings")
def update_settings(settings: SettingsInput):
    try:
        if settings.gemini_api_key is not None:
            os.environ["GEMINI_API_KEY"] = settings.gemini_api_key
            set_key(ENV_FILE, "GEMINI_API_KEY", settings.gemini_api_key)
            import rag_service
            import llm_service
            rag_service._gemini_client = None
            llm_service._gemini_client = None

        if settings.mistral_api_key is not None:
            os.environ["MISTRAL_API_KEY"] = settings.mistral_api_key
            set_key(ENV_FILE, "MISTRAL_API_KEY", settings.mistral_api_key)
            set_key(ENV_FILE, "ministral", settings.mistral_api_key)
            set_key(ENV_FILE, "mistral", settings.mistral_api_key)
            import llm_service
            llm_service._mistral_client = None

        return {"message": "設定已儲存"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/settings")
def delete_settings():
    try:
        # 清除 Gemini API Key
        if "GEMINI_API_KEY" in os.environ:
            del os.environ["GEMINI_API_KEY"]
        set_key(ENV_FILE, "GEMINI_API_KEY", "")
        
        # 清除 Mistral API Key
        for key in ["MISTRAL_API_KEY", "ministral", "mistral"]:
            if key in os.environ:
                del os.environ[key]
            set_key(ENV_FILE, key, "")
            
        import rag_service
        import llm_service
        rag_service._gemini_client = None
        llm_service._gemini_client = None
        llm_service._mistral_client = None
        return {"message": "設定已移除"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/models")
async def get_models():
    """
    取得可用模型列表，包含 Gemini 雲端模型、Mistral AI 模型與本地 Ollama 模型。
    """
    import requests
    
    # 預設的 Gemini 雲端模型與 Mistral AI 雲端模型
    llm_models = [
        {"name": "gemini-2.5-flash", "display_name": "Gemini 2.5 Flash", "provider": "gemini"},
        {"name": "mistral-large-latest", "display_name": "Mistral Large (Mistral AI)", "provider": "mistral"},
        {"name": "pixtral-12b-latest", "display_name": "Pixtral 12B (Mistral AI - 支援圖片)", "provider": "mistral"},
        {"name": "mistral-small-latest", "display_name": "Mistral Small (Mistral AI)", "provider": "mistral"},
    ]
    embedding_models = [
        {"name": "gemini-embedding-2", "display_name": "Gemini Embedding 2", "provider": "gemini"},
        {"name": "jinaai/jina-clip-v2", "display_name": "Jina CLIP v2 (HuggingFace)", "provider": "transformers"},
        {"name": "qwen3-vl-embedding", "display_name": "Qwen3-VL Embedding 2B (本地)", "provider": "transformers"}
    ]
    
    # 強制加入使用者指定的本地 LLM 模型
    allowed_llms = ["qwen3.5:2b", "qwen3.5:9b"]
    for m in allowed_llms:
        display_name = m.replace("qwen", "Qwen")
        llm_models.append({
            "name": m,
            "display_name": f"{display_name} (本地)",
            "provider": "ollama"
        })
        
    return JSONResponse(content={
        "llm": llm_models,
        "embedding": embedding_models
    })


# ========== 筆記本 API ==========


@app.get("/api/notebooks")
async def list_notebooks():
    """
    取得所有筆記本列表。

    回傳:
        筆記本陣列，每個元素包含 id、title、files、created_at、updated_at、
        embedding_model、llm_model
    """
    notebooks = database.get_all_notebooks()
    return JSONResponse(content=notebooks)


@app.post("/api/notebooks")
async def create_notebook(
    background_tasks: BackgroundTasks,
    title: str = Form(...),
    embedding_model: str = Form(...),
    llm_model: str = Form(...),
    files: list[UploadFile] = File([]),
):
    """
    建立新的筆記本並上傳檔案。

    使用 multipart/form-data 接收：
    - title: 筆記本標題
    - embedding_model: 嵌入模型名稱
    - llm_model: 語言模型名稱
    - files[]: 上傳的檔案列表（可選）

    檔案會儲存至 uploads/ 目錄（帶 UUID 前綴以避免衝突），
    並在背景任務中進行文字擷取和嵌入向量生成。
    """
    notebook_id = str(uuid.uuid4())
    original_filenames = []
    uploaded_filenames = []
    saved_file_paths = []

    # 儲存上傳的檔案
    for upload_file in files:
        if upload_file.filename:
            original_filenames.append(upload_file.filename)

            # 使用 UUID 前綴避免檔案名稱衝突
            safe_filename = f"{uuid.uuid4()}_{upload_file.filename}"
            file_path = os.path.join(UPLOADS_DIR, safe_filename)

            with open(file_path, "wb") as f:
                content = await upload_file.read()
                f.write(content)

            uploaded_filenames.append(safe_filename)
            saved_file_paths.append(file_path)

    # 在資料庫中建立筆記本記錄
    notebook = database.create_notebook(
        notebook_id=notebook_id,
        title=title,
        files=original_filenames,
        uploaded_files=uploaded_filenames,
        embedding_model=embedding_model,
        llm_model=llm_model,
    )
    
    notebook_logger.log_event(notebook_id, "INFO", f"筆記本已建立: {title} (Embedding: {embedding_model}, LLM: {llm_model})")
    if original_filenames:
        notebook_logger.log_event(notebook_id, "UPLOAD", f"已上傳檔案: {', '.join(original_filenames)}")

    # 在背景任務中處理上傳的檔案（文字擷取、分塊、嵌入向量生成）
    if saved_file_paths:
        background_tasks.add_task(
            rag_service.process_uploaded_files,
            notebook_id,
            saved_file_paths,
            embedding_model,
        )

    return JSONResponse(content=notebook, status_code=201)


@app.post("/api/notebooks/{notebook_id}/vectorize")
async def re_vectorize(notebook_id: str, background_tasks: BackgroundTasks):
    notebook = database.get_notebook(notebook_id)
    if not notebook:
        raise HTTPException(status_code=404, detail="找不到筆記本")

    # 檢查是否有實際檔名（支援遷移前資料庫的向後相容）
    file_paths = []
    actual_files = notebook.get("uploaded_files") or notebook.get("files", [])
    for f in actual_files:
        file_paths.append(os.path.join(UPLOADS_DIR, f))

    database.update_notebook_vector_status(notebook_id, "pending")
    notebook_logger.log_event(notebook_id, "VECTORIZE", "重新啟動向量化處理")
    background_tasks.add_task(
        rag_service.process_uploaded_files,
        notebook_id,
        file_paths,
        notebook["embedding_model"],
    )
    return {"message": "已開始重新向量化"}


@app.get("/api/notebooks/{notebook_id}")
async def get_notebook(notebook_id: str):
    """
    取得指定筆記本的詳細資訊（含摘要）。

    路徑參數:
        notebook_id: 筆記本的唯一識別碼

    回傳:
        筆記本詳細資訊，包含 summary 欄位
    """
    notebook = database.get_notebook(notebook_id)
    if notebook is None:
        return JSONResponse(
            content={"error": "找不到指定的筆記本"}, status_code=404
        )
    return JSONResponse(content=notebook)


@app.get("/api/notebooks/{notebook_id}/chunks")
async def get_notebook_chunks(notebook_id: str):
    """
    取得指定筆記本的解析分塊資料。
    """
    notebook = database.get_notebook(notebook_id)
    if notebook is None:
        return JSONResponse(
            content={"error": "找不到指定的筆記本"}, status_code=404
        )

    store = rag_service.load_vector_store(notebook_id)
    if store is None:
        return JSONResponse(
            content={"chunks": [], "message": "此筆記本尚未完成向量化或無可用資料。"}
        )

    chunks, _ = store
    
    # 格式化為統一的 dict 列表，相容於舊的單純 list[str]
    formatted_chunks = []
    for chunk in chunks:
        if isinstance(chunk, str):
            formatted_chunks.append({"text": chunk})
        else:
            formatted_chunks.append(chunk)

    # 讀取最乾淨的原始全文 (raw_text.txt)
    store_dir = os.path.join(rag_service.VECTOR_STORE_DIR, notebook_id)
    raw_text_path = os.path.join(store_dir, "raw_text.txt")
    full_text = ""
    
    if os.path.exists(raw_text_path):
        try:
            with open(raw_text_path, "r", encoding="utf-8") as f:
                full_text = f.read()
        except Exception as e:
            logger.error(f"讀取原始全文檔失敗: {e}")

    # 若全文檔不存在（可能是升級前的舊筆記本），嘗試從上傳目錄中動態重建
    if not full_text:
        actual_files = notebook.get("uploaded_files") or notebook.get("files", [])
        file_paths = [os.path.join(UPLOADS_DIR, f) for f in actual_files]
        valid_paths = [p for p in file_paths if os.path.exists(p)]
        
        if valid_paths:
            try:
                full_text = rag_service.extract_full_text(valid_paths, notebook_id=notebook_id)
                # 寫入儲存以供下次快速讀取
                os.makedirs(store_dir, exist_ok=True)
                with open(raw_text_path, "w", encoding="utf-8") as f:
                    f.write(full_text)
                logger.info(f"成功為舊筆記本 {notebook_id} 重建原始全文檔")
            except Exception as e:
                logger.error(f"重建原始全文檔失敗: {e}")
        
    # 如果真的完全找不到原始檔案，才退回至 chunk 拼接 (帶有重疊字元，最後防線)
    if not full_text:
        full_text_parts = [c.get("text", "") for c in formatted_chunks]
        full_text = "\n\n".join(full_text_parts)

    return JSONResponse(content={"chunks": formatted_chunks, "full_text": full_text})


@app.delete("/api/notebooks/{notebook_id}")
async def delete_notebook(notebook_id: str):
    """
    刪除指定的筆記本及其所有關聯資料。

    刪除操作包含：
    1. 資料庫記錄（筆記本、聊天記錄、模型統計）
    2. 向量儲存目錄
    3. 上傳的檔案

    路徑參數:
        notebook_id: 筆記本的唯一識別碼
    """
    # 先取得筆記本資訊，以便後續刪除檔案
    notebook = database.get_notebook(notebook_id)

    # 從資料庫刪除（級聯刪除聊天記錄和統計資料）
    deleted = database.delete_notebook(notebook_id)
    if not deleted:
        return JSONResponse(
            content={"error": "找不到指定的筆記本"}, status_code=404
        )

    # 刪除向量儲存
    rag_service.delete_vector_store(notebook_id)

    # 刪除上傳的檔案（搜尋 uploads 目錄中與此筆記本相關的檔案）
    if notebook and os.path.exists(UPLOADS_DIR):
        for filename in os.listdir(UPLOADS_DIR):
            # 上傳的檔案使用 UUID 前綴，嘗試配對原始檔名
            for original_name in notebook.get("files", []):
                if filename.endswith(f"_{original_name}"):
                    file_path = os.path.join(UPLOADS_DIR, filename)
                    try:
                        os.remove(file_path)
                        logger.info(f"已刪除上傳檔案：{file_path}")
                    except OSError as e:
                        logger.warning(f"刪除檔案失敗：{file_path}，錯誤：{e}")

    # 4. 刪除相關的 log 檔案
    log_file_path = os.path.join("logs", f"{notebook_id}.log")
    if os.path.exists(log_file_path):
        try:
            os.remove(log_file_path)
        except Exception as e:
            logger.error(f"無法刪除 log 檔案 {log_file_path}: {e}")

    return JSONResponse(content={"message": "筆記本已成功刪除"})


# ========== 摘要 API ==========


@app.post("/api/notebooks/{notebook_id}/summary")
async def generate_summary(notebook_id: str):
    """
    生成筆記本的學術摘要（SSE 串流回應）。

    透過 Server-Sent Events 逐 token 回傳生成內容：
    - event: token → 每個生成的文字片段
    - event: done  → 串流結束

    摘要生成完成後會自動儲存至資料庫，重新開啟筆記本時無需重新生成。

    路徑參數:
        notebook_id: 筆記本的唯一識別碼
    """
    notebook = database.get_notebook(notebook_id)
    if notebook is None:
        return JSONResponse(
            content={"error": "找不到指定的筆記本"}, status_code=404
        )

    llm_model = notebook["llm_model"]
    embedding_model = notebook["embedding_model"]

    stream = llm_service.stream_summary(
        notebook_id=notebook_id,
        llm_model=llm_model,
        embedding_model=embedding_model,
    )

    def on_summary_complete(full_text: str):
        """
        摘要串流完成後的回呼函式：
        將完整摘要寫入資料庫並記錄事件。
        """
        if full_text.strip():
            database.update_notebook_summary(notebook_id, full_text)
            logger.info(f"摘要已保存至資料庫：notebook_id={notebook_id}, 長度={len(full_text)}")
            notebook_logger.log_event(notebook_id, "SUMMARY_SAVED", f"摘要已保存，共 {len(full_text)} 字元")

    return StreamingResponse(
        sse_generator(stream, on_complete=on_summary_complete),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ========== 聊天 API ==========


@app.get("/api/notebooks/{notebook_id}/chat/history")
async def get_chat_history(notebook_id: str):
    """
    取得指定筆記本的聊天記錄。

    路徑參數:
        notebook_id: 筆記本的唯一識別碼

    回傳:
        聊天記錄陣列，每筆包含 id、role、content、timestamp
    """
    notebook = database.get_notebook(notebook_id)
    if notebook is None:
        return JSONResponse(
            content={"error": "找不到指定的筆記本"}, status_code=404
        )

    history = database.get_chat_history(notebook_id)
    return JSONResponse(content=history)


@app.post("/api/notebooks/{notebook_id}/chat")
async def chat(notebook_id: str, request: Request):
    """
    與筆記本進行 RAG 增強的聊天（SSE 串流回應）。

    接收 JSON 請求體：
    {
        "message": "使用者的問題",
        "llm_model": "模型名稱（可選，預設使用筆記本設定）"
    }

    透過 Server-Sent Events 逐 token 回傳生成內容。

    路徑參數:
        notebook_id: 筆記本的唯一識別碼
    """
    notebook = database.get_notebook(notebook_id)
    if notebook is None:
        return JSONResponse(
            content={"error": "找不到指定的筆記本"}, status_code=404
        )

    # 解析 JSON 請求體
    body = await request.json()
    message = body.get("message", "")
    llm_model = body.get("llm_model", notebook["llm_model"])
    use_reranker = body.get("use_reranker", True)

    if not message.strip():
        return JSONResponse(
            content={"error": "訊息不可為空"}, status_code=400
        )

    # 取得現有聊天記錄
    chat_history = database.get_chat_history(notebook_id)

    stream = llm_service.stream_chat(
        notebook_id=notebook_id,
        query=message,
        llm_model=llm_model,
        embedding_model=notebook["embedding_model"],
        chat_history=chat_history,
        use_reranker=use_reranker,
    )

    return StreamingResponse(
        sse_generator(stream),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ========== 模型統計 API ==========


@app.get("/api/models/stats")
async def get_model_stats():
    """
    取得所有模型的使用統計資料。

    回傳:
        依模型類型（embedding / llm）分組的統計資料，
        包含各模型的總呼叫次數及在各筆記本中的使用情況。
    """
    stats = database.get_model_stats()
    return JSONResponse(content=stats)


# ========== 應用程式啟動入口 ==========

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
