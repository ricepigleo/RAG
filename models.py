"""Ollama, embedding, and reranker model setup."""
import subprocess
import time

import requests
import torch
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder

import config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
llm_instance = None
current_llm_config = None

print(f"🖥️ 偵測運算裝置: {DEVICE}")
print("⏳ 正在載入 Embedding 模型...")
embeddings = HuggingFaceEmbeddings(
    model_name=config.EMBEDDING_MODEL_NAME,
    model_kwargs={"device": DEVICE},
    encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
)
print("✅ Embedding 模型載入完成！")

print("⏳ 正在載入 Cross-Encoder Reranker 模型...")
reranker = CrossEncoder(
    config.RERANKER_MODEL_NAME,
    device=DEVICE,
    model_kwargs={"torch_dtype": torch.float16} if DEVICE == "cuda" else {},
)
print("✅ Reranker 模型載入完成！")
def ensure_ollama_running():
    """確保 Ollama 背景服務已啟動，若未啟動則自動拉起"""
    try:
        if requests.get("http://localhost:11434", timeout=2).status_code == 200:
            return
    except Exception:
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
        except Exception:
            time.sleep(2)
    raise RuntimeError("❌ 無法連線至 Ollama (http://localhost:11434)，請確認是否已完成安裝。")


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
            keep_alive="30m",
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
