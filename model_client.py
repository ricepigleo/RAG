"""Client and startup helper for the persistent model service."""
from pathlib import Path
import subprocess
import sys
import time

import requests
from langchain_core.embeddings import Embeddings

import config

SERVICE_URL = "http://127.0.0.1:8765"


def service_ready():
    try:
        response = requests.get(f"{SERVICE_URL}/health", timeout=2)
    except requests.RequestException:
        return False
    response.raise_for_status()
    info = response.json()
    if (info.get("service") != "rag-models-v1" or
        info.get("embedding") != config.EMBEDDING_MODEL_NAME or
        info.get("reranker") != config.RERANKER_MODEL_NAME):
        raise RuntimeError("模型服務設定不同，請先停止舊的 model_service.py 再啟動。")
    return True


def ensure_model_service():
    if service_ready():
        return
    script = Path(__file__).with_name("model_service.py")
    log_path = Path("/tmp/rag-model-service.log") if sys.platform != "win32" else script.with_suffix(".log")
    with log_path.open("a", encoding="utf-8") as log:
        subprocess.Popen([sys.executable, str(script)], stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
    print(f"正在啟動模型服務，紀錄位於 {log_path}")
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        if service_ready():
            return
        time.sleep(2)
    raise RuntimeError(f"模型服務啟動逾時，請查看 {log_path}")


def request_result(path, data):
    response = requests.post(f"{SERVICE_URL}/{path}", json=data, timeout=600)
    response.raise_for_status()
    return response.json()["result"]


class RemoteEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return request_result("embed", {"texts": texts})

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class RemoteReranker:
    def predict(self, pairs):
        return request_result("rerank", {"pairs": pairs})
