"""Lightweight Ollama service startup helpers."""
import subprocess
import time

import requests


def ensure_ollama_running():
    """Start the Ollama service if it is not already responding."""
    try:
        if requests.get("http://localhost:11434", timeout=2).status_code == 200:
            return
    except requests.RequestException:
        pass

    print("⚠️ 偵測到 Ollama 服務未啟動，正在背景啟動...")
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(30):
        try:
            if requests.get("http://localhost:11434", timeout=2).status_code == 200:
                print("✅ Ollama 服務已啟動！")
                return
        except requests.RequestException:
            time.sleep(2)
    raise RuntimeError(
        "❌ 無法連線至 Ollama (http://localhost:11434)，請確認 Ollama 已安裝並可執行。"
    )
