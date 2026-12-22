"""Ollama model setup and persistent model service clients."""
import subprocess
import time

import requests
from langchain_ollama import ChatOllama

import config
from model_client import RemoteEmbeddings, RemoteReranker
from ollama_runtime import ensure_ollama_running

llm_instance = None
current_llm_config = None
embeddings = RemoteEmbeddings()
reranker = RemoteReranker()


def ensure_model_available(model_name: str):
    """檢查本地是否已有指定模型，若無則自動執行 ollama pull"""
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            if model_name in models or any(m.startswith(f"{model_name}:") for m in models):
                return
    except Exception:
        pass

    print(f"📥 本地尚未找到模型「{model_name}」，正在自動下載...")
    subprocess.run(["ollama", "pull", model_name], check=True)
    print(f"✅ 模型「{model_name}」下載完成！")


def get_llm(
    temperature: float = 0.1,
    top_p: float = 0.9,
    max_new_tokens: int = 512,
    num_ctx: int = 4096,
) -> ChatOllama:
    """複用 ChatOllama 實例，若參數（如 top_p）變更則自動更新實例設定"""
    global llm_instance, current_llm_config
    ensure_ollama_running()
    target_config = (config.MODEL_NAME, temperature, top_p, max_new_tokens, num_ctx)
    if llm_instance is None or current_llm_config != target_config:
        ensure_model_available(config.MODEL_NAME)
        llm_instance = ChatOllama(
            model=config.MODEL_NAME,
            base_url="http://localhost:11434",
            temperature=temperature,
            top_p=top_p,
            num_predict=max_new_tokens,
            num_ctx=num_ctx,
            keep_alive=-1,
        )
        current_llm_config = target_config
    return llm_instance


def warmup_llm(llm: ChatOllama):
    """預熱模型，避免第一次正式提問承受完整冷啟動延遲"""
    try:
        print("🔥 正在預熱 Ollama 模型...")
        t0 = time.time()
        llm.invoke("回覆：OK")
        print(f"✅ 模型預熱完成（耗時 {time.time() - t0:.1f} 秒）")
    except Exception as e:
        print(f"⚠️ 預熱略過: {e}")
