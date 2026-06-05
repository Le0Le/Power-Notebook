import os
import datetime

LOGS_DIR = "logs"

def log_event(notebook_id: str, event_type: str, message: str):
    """
    將事件寫入專屬於該筆記本的日誌檔中。
    日誌檔會被儲存在 logs/{notebook_id}.log
    
    格式: [YYYY-MM-DD HH:MM:SS] [EVENT_TYPE] - message
    """
    # 確保 logs 目錄存在
    os.makedirs(LOGS_DIR, exist_ok=True)
    
    log_file_path = os.path.join(LOGS_DIR, f"{notebook_id}.log")
    
    # 取得現在的格式化時間
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    log_entry = f"[{timestamp}] [{event_type.upper()}] - {message}\n"
    
    try:
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(log_entry)
    except Exception as e:
        print(f"無法寫入筆記本日誌 {notebook_id}: {e}")

