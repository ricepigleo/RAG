# Ollama RAG 問答系統

原本的 rag-test.ipynb 已拆成多個 Python 模組，保留 PDF/Excel 匯入、Excel 表格解析、Chroma 向量庫、Ollama 問答、Cross-Encoder 重排、複合問題拆解與 Gradio 介面。

## 模組

- main.py：啟動 Gradio 應用程式
- ui.py：文件上傳、參數控制與問答介面
- documents.py：PDF/Excel 解析、文本切片與暫存向量庫
- rag.py：向量檢索、Rerank、回答與問題拆解
- models.py：Embedding、Reranker 與 Ollama 模型管理
- state.py：介面與處理流程共用狀態
- config.py：模型名稱與除錯設定

- model_service.py：獨立載入並保留 Embedding 與 Reranker
- model_client.py：啟動及呼叫模型服務

## 啟動

1. 安裝 Python 3.10+、Ollama，以及可用的 CPU 或 CUDA PyTorch 環境。
2. 在專案資料夾執行 python -m pip install -r requirements.txt。
3. 執行 ollama pull gemma4:e4b（程式也會在需要時自動啟動 Ollama 並下載模型）。
4. 執行 python main.py，開啟 Gradio 顯示的網址。

第一次啟動時也會下載 embedding 與 reranker 模型。Gradio 保留原本的 share=True 設定，會建立可透過網際網路存取的分享網址。

Gradio 重啟時會沿用模型服務。若更改模型設定或服務程式，請先停止舊的 model_service.py 程序，再啟動應用程式。Ollama 模型會要求持續留在記憶體。
