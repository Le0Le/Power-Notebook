"""
Ollama 連線協助工具 - 用於在 WSL2 與 Windows 混合環境下自動偵測正確的 Ollama API 連線網址。
"""

import os
import logging
import urllib.request
import subprocess

logger = logging.getLogger(__name__)

def get_wsl_gateway_ip() -> str:
    """
    獲取 WSL2 的 Windows 宿主機閘道 IP。
    - 優先嘗試解析 `ip route show default` 以防範 VPN (如 OpenVPN) 覆蓋 resolv.conf nameserver。
    - 其次退回到讀取 `/etc/resolv.conf` 中的 nameserver。
    - 預設 fallback 到 "127.0.0.1"。
    """
    # 1. 優先嘗試執行 ip route show default
    try:
        res = subprocess.run(
            ["ip", "route", "show", "default"],
            capture_output=True,
            text=True,
            timeout=1
        )
        if res.returncode == 0 and res.stdout:
            # 格式: default via 172.29.192.1 dev eth0 proto kernel ...
            parts = res.stdout.strip().split()
            if "via" in parts:
                via_idx = parts.index("via")
                if via_idx + 1 < len(parts):
                    return parts[via_idx + 1]
    except Exception:
        pass
        
    # 2. 如果失敗，退回到讀取 /etc/resolv.conf
    if os.path.exists("/etc/resolv.conf"):
        try:
            with open("/etc/resolv.conf", "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip().startswith("nameserver"):
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            return parts[1]
        except Exception as e:
            logger.warning(f"解析 /etc/resolv.conf 失敗: {e}")
            
    return "127.0.0.1"

def get_ollama_base_url() -> str:
    """
    動態獲取 Ollama 的 Base URL。
    - 優先使用環境變數 OLLAMA_BASE_URL。
    - 其次檢測 localhost:11434 是否可用。
    - 如果在 WSL2 下，嘗試檢測正確的 Windows Host IP。
    - 最後 fallback 到 http://localhost:11434。
    """
    # 1. 優先使用環境變數
    env_url = os.environ.get("OLLAMA_BASE_URL")
    if env_url:
        return env_url.rstrip("/")
        
    # 2. 測試 localhost 是否可用（快速探測，設定超時 0.3 秒）
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=0.3) as r:
            if r.status == 200:
                return "http://localhost:11434"
    except Exception:
        pass

    # 3. 嘗試偵測 WSL2 gateway IP (防範 VPN 干擾)
    ip = get_wsl_gateway_ip()
    if ip and ip != "127.0.0.1":
        # 測試連線（快速探測，設定超時 0.3 秒）
        try:
            req = urllib.request.Request(f"http://{ip}:11434/api/tags")
            with urllib.request.urlopen(req, timeout=0.3) as r:
                if r.status == 200:
                    logger.info(f"成功偵測到 Windows 主機的 Ollama 服務於 {ip}")
                    return f"http://{ip}:11434"
        except Exception:
            pass
        # 如果測試失敗但解析出 IP，仍將其作為 WSL Gateway fallback
        logger.info(f"偵測到 WSL2 nameserver {ip}，但探測失敗。將其作為 fallback 連線網址。")
        return f"http://{ip}:11434"

    # 4. 預設 fallback 到 localhost
    return "http://localhost:11434"
