"""Keep embedding and reranking models loaded in a separate process."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

import config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
embeddings = HuggingFaceEmbeddings(
    model_name=config.EMBEDDING_MODEL_NAME,
    model_kwargs={"device": DEVICE},
    encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
)
reranker = CrossEncoder(
    config.RERANKER_MODEL_NAME,
    device=DEVICE,
    model_kwargs={"torch_dtype": torch.float16} if DEVICE == "cuda" else {},
)


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.respond(200, {"service": "rag-models-v1", "embedding": config.EMBEDDING_MODEL_NAME,
                               "reranker": config.RERANKER_MODEL_NAME})
        else:
            self.respond(404, {"error": "Not found"})

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(size))
            if self.path == "/embed":
                result = embeddings.embed_documents(data["texts"])
            elif self.path == "/rerank":
                result = [float(score) for score in reranker.predict(data["pairs"])]
            else:
                self.respond(404, {"error": "Not found"})
                return
            self.respond(200, {"result": result})
        except Exception as exc:
            self.respond(500, {"error": str(exc)})


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
