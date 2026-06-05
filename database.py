"""
資料庫模組 - 負責 SQLite 資料庫的初始化與所有資料操作。

使用 threading.local() 確保多執行緒環境下的連線安全。
資料庫檔案儲存於專案根目錄的 study_tool.db。
"""

import sqlite3
import threading
import json
from datetime import datetime, timezone

# 資料庫檔案路徑
DB_PATH = "study_tool.db"

# 使用 threading.local() 儲存每個執行緒獨立的資料庫連線
_thread_local = threading.local()


def _get_connection() -> sqlite3.Connection:
    """
    取得目前執行緒的資料庫連線。
    若尚未建立連線，則建立新連線並啟用外鍵約束。
    """
    if not hasattr(_thread_local, "connection") or _thread_local.connection is None:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        _thread_local.connection = conn
    return _thread_local.connection


def init_db() -> None:
    """
    初始化資料庫：建立所有必要的資料表，並啟用 WAL 模式以提升並行效能。
    """
    conn = _get_connection()

    # 啟用 WAL（Write-Ahead Logging）模式，提升讀寫並行效能
    conn.execute("PRAGMA journal_mode=WAL")

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS notebooks (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            files TEXT DEFAULT '[]',
            uploaded_files TEXT DEFAULT '[]',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            llm_model TEXT NOT NULL,
            summary TEXT DEFAULT '',
            vector_status TEXT DEFAULT 'pending'
        );

        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            notebook_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS model_stats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            notebook_id TEXT NOT NULL,
            model_name TEXT NOT NULL,
            model_type TEXT NOT NULL,
            call_count INTEGER DEFAULT 0,
            tokens_used INTEGER DEFAULT 0,
            FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
        );
    """)
    
    # 檢查並遷移舊版 schema：如果 vector_status 欄位不存在則新增
    cursor = conn.execute("PRAGMA table_info(notebooks)")
    columns = [col["name"] for col in cursor.fetchall()]
    if "vector_status" not in columns:
        conn.execute("ALTER TABLE notebooks ADD COLUMN vector_status TEXT DEFAULT 'pending'")
        
    conn.commit()


def create_notebook(
    notebook_id: str,
    title: str,
    files: list[str],
    uploaded_files: list[str],
    embedding_model: str,
    llm_model: str,
) -> dict:
    """
    建立新的筆記本記錄。

    參數:
        notebook_id: 筆記本的唯一識別碼
        title: 筆記本標題
        files: 原始檔案名稱列表（用於顯示）
        uploaded_files: 伺服器端 UUID 前綴檔名列表（用於存取 PDF）
        embedding_model: 使用的嵌入模型名稱
        llm_model: 使用的語言模型名稱

    回傳:
        包含筆記本所有欄位的字典
    """
    conn = _get_connection()
    now = datetime.now(timezone.utc).isoformat()
    files_json = json.dumps(files, ensure_ascii=False)
    uploaded_files_json = json.dumps(uploaded_files, ensure_ascii=False)

    conn.execute(
        """
        INSERT INTO notebooks (id, title, files, uploaded_files, created_at, updated_at, embedding_model, llm_model, vector_status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending')
        """,
        (notebook_id, title, files_json, uploaded_files_json, now, now, embedding_model, llm_model),
    )
    conn.commit()

    return {
        "id": notebook_id,
        "title": title,
        "files": files,
        "uploaded_files": uploaded_files,
        "created_at": now,
        "updated_at": now,
        "embedding_model": embedding_model,
        "llm_model": llm_model,
        "summary": "",
        "vector_status": "pending",
    }


def get_all_notebooks() -> list[dict]:
    """
    取得所有筆記本的列表。

    回傳:
        筆記本字典列表，每個字典包含筆記本的基本資訊。
        files 欄位會從 JSON 字串解析為 Python 列表。
    """
    conn = _get_connection()
    cursor = conn.execute(
        "SELECT id, title, files, uploaded_files, created_at, updated_at, embedding_model, llm_model, vector_status FROM notebooks ORDER BY updated_at DESC"
    )
    rows = cursor.fetchall()

    results = []
    for row in rows:
        notebook = dict(row)
        # 將 files 和 uploaded_files 從 JSON 字串解析為列表
        notebook["files"] = json.loads(notebook["files"])
        notebook["uploaded_files"] = json.loads(notebook.get("uploaded_files") or "[]")
        results.append(notebook)

    return results


def get_notebook(notebook_id: str) -> dict | None:
    """
    根據 ID 取得單一筆記本的詳細資訊（含摘要）。

    參數:
        notebook_id: 筆記本的唯一識別碼

    回傳:
        筆記本字典（含 summary 欄位），若不存在則回傳 None
    """
    conn = _get_connection()
    cursor = conn.execute(
        "SELECT id, title, files, uploaded_files, created_at, updated_at, embedding_model, llm_model, summary, vector_status FROM notebooks WHERE id = ?",
        (notebook_id,),
    )
    row = cursor.fetchone()

    if row is None:
        return None

    notebook = dict(row)
    notebook["files"] = json.loads(notebook["files"])
    notebook["uploaded_files"] = json.loads(notebook.get("uploaded_files") or "[]")
    return notebook


def delete_notebook(notebook_id: str) -> bool:
    """
    刪除指定的筆記本及其關聯的聊天記錄和模型統計（透過外鍵級聯刪除）。

    參數:
        notebook_id: 筆記本的唯一識別碼

    回傳:
        若成功刪除回傳 True，若筆記本不存在回傳 False
    """
    conn = _get_connection()
    cursor = conn.execute("DELETE FROM notebooks WHERE id = ?", (notebook_id,))
    conn.commit()
    return cursor.rowcount > 0


def update_notebook_vector_status(notebook_id: str, status: str) -> None:
    """
    更新筆記本的向量化狀態。

    參數:
        notebook_id: 筆記本的唯一識別碼
        status: 狀態字串 ('pending', 'completed', 'failed')
    """
    conn = _get_connection()
    conn.execute(
        "UPDATE notebooks SET vector_status = ? WHERE id = ?",
        (status, notebook_id),
    )
    conn.commit()


def update_notebook_summary(notebook_id: str, summary: str) -> None:
    """
    更新筆記本的摘要內容，並同時更新 updated_at 時間戳。

    參數:
        notebook_id: 筆記本的唯一識別碼
        summary: 新的摘要內容
    """
    conn = _get_connection()
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "UPDATE notebooks SET summary = ?, updated_at = ? WHERE id = ?",
        (summary, now, notebook_id),
    )
    conn.commit()


def add_chat(notebook_id: str, role: str, content: str) -> dict:
    """
    新增一則聊天訊息記錄。

    參數:
        notebook_id: 所屬筆記本的識別碼
        role: 訊息角色（'user' 或 'assistant'）
        content: 訊息內容

    回傳:
        包含 id、notebook_id、role、content、timestamp 的字典
    """
    conn = _get_connection()
    now = datetime.now(timezone.utc).isoformat()
    cursor = conn.execute(
        """
        INSERT INTO chats (notebook_id, role, content, timestamp)
        VALUES (?, ?, ?, ?)
        """,
        (notebook_id, role, content, now),
    )
    conn.commit()

    return {
        "id": cursor.lastrowid,
        "notebook_id": notebook_id,
        "role": role,
        "content": content,
        "timestamp": now,
    }


def get_chat_history(notebook_id: str) -> list[dict]:
    """
    取得指定筆記本的所有聊天記錄，按時間順序排列。

    參數:
        notebook_id: 筆記本的唯一識別碼

    回傳:
        聊天記錄字典列表，每筆包含 id、role、content、timestamp
    """
    conn = _get_connection()
    cursor = conn.execute(
        "SELECT id, role, content, timestamp FROM chats WHERE notebook_id = ? ORDER BY timestamp ASC",
        (notebook_id,),
    )
    return [dict(row) for row in cursor.fetchall()]


def increment_model_stats(
    notebook_id: str, model_name: str, model_type: str, tokens: int = 0
) -> None:
    """
    更新模型使用統計（upsert 模式）。
    若該筆記本對應的模型統計已存在，則累加呼叫次數和 token 使用量；
    若不存在，則新建一筆記錄。

    參數:
        notebook_id: 筆記本的唯一識別碼
        model_name: 模型名稱（如 'gemini-3.5-flash'、'qwen3.6'）
        model_type: 模型類型（'llm' 或 'embedding'）
        tokens: 本次使用的 token 數量
    """
    conn = _get_connection()

    # 先嘗試查詢是否已有對應的統計記錄
    cursor = conn.execute(
        "SELECT id FROM model_stats WHERE notebook_id = ? AND model_name = ? AND model_type = ?",
        (notebook_id, model_name, model_type),
    )
    existing = cursor.fetchone()

    if existing:
        # 已存在：累加呼叫次數與 token 使用量
        conn.execute(
            "UPDATE model_stats SET call_count = call_count + 1, tokens_used = tokens_used + ? WHERE id = ?",
            (tokens, existing["id"]),
        )
    else:
        # 不存在：插入新記錄
        conn.execute(
            """
            INSERT INTO model_stats (notebook_id, model_name, model_type, call_count, tokens_used)
            VALUES (?, ?, ?, 1, ?)
            """,
            (notebook_id, model_name, model_type, tokens),
        )

    conn.commit()


def get_model_stats() -> dict:
    """
    取得所有模型的使用統計，按模型類型（embedding / llm）分組。

    回傳:
        結構如下的字典：
        {
            "embedding": [
                {
                    "model_name": "gemini-embedding-2",
                    "total_tokens": 10500,
                    "notebooks": [
                        {"notebook_id": "...", "title": "...", "tokens": 5000},
                        ...
                    ]
                },
                ...
            ],
            "llm": [...]
        }
    """
    conn = _get_connection()

    result = {"embedding": [], "llm": []}

    for model_type in ["embedding", "llm"]:
        # 取得該類型下所有不重複的模型名稱
        model_cursor = conn.execute(
            "SELECT DISTINCT model_name FROM model_stats WHERE model_type = ?",
            (model_type,),
        )
        model_names = [row["model_name"] for row in model_cursor.fetchall()]

        for model_name in model_names:
            # 取得該模型在各筆記本的使用統計
            stats_cursor = conn.execute(
                """
                SELECT ms.notebook_id, n.title, ms.tokens_used
                FROM model_stats ms
                LEFT JOIN notebooks n ON ms.notebook_id = n.id
                WHERE ms.model_name = ? AND ms.model_type = ? AND ms.tokens_used > 0
                ORDER BY ms.tokens_used DESC
                """,
                (model_name, model_type),
            )
            notebook_stats = stats_cursor.fetchall()

            if notebook_stats:
                total_tokens = sum(row["tokens_used"] for row in notebook_stats)
                result[model_type].append(
                    {
                        "model_name": model_name,
                        "total_tokens": total_tokens,
                        "notebooks": [
                            {
                                "notebook_id": row["notebook_id"],
                                "title": row["title"] or "未知筆記本",
                                "tokens": row["tokens_used"],
                            }
                            for row in notebook_stats
                        ],
                    }
                )

    return result
