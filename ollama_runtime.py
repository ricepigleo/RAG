"""Lightweight Ollama service startup helpers."""
import os
import shutil
import subprocess
import time

import requests


def ensure_ollama_installed():
    """Install Ollama in a Colab runtime when the executable is missing."""
    if shutil.which("ollama"):
        return
    if "COLAB_RELEASE_TAG" not in os.environ:
        raise RuntimeError("找不到 Ollama。請先在此執行環境安裝 Ollama。")
    if not shutil.which("zstd"):
        print("正在安裝 zstd...")
        subprocess.run(["apt-get", "update"], check=True)
        subprocess.run(["apt-get", "install", "-y", "zstd"], check=True)
    print("正在 Colab 安裝 Ollama...")
    subprocess.run(
        ["bash", "-o", "pipefail", "-c", "curl -fsSL https://ollama.com/install.sh | sh"],
        check=True,
    )
    if not shutil.which("ollama"):
        raise RuntimeError("Ollama 安裝後仍找不到執行檔。")


def ensure_ollama_running():
    """Start the Ollama service if it is not already responding."""
    try:
        if requests.get("http://localhost:11434", timeout=2).status_code == 200:
            return
    except requests.RequestException:
        pass

    ensure_ollama_installed()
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
