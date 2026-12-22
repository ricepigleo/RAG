"""Gradio interface and callbacks."""
import time
import traceback

import gradio as gr

import config
import documents
import models
import rag
import state
def create_interface():
    with gr.Blocks(title="Ollama 本地端 RAG 問答系統（Gemma 4 E4B）") as demo:
        gr.Markdown("# 🚀 Ollama 本地端 RAG 問答系統（Gemma 4 E4B + Rerank）")

        with gr.Tab("1. 文件上傳與處理"):
            file_upload = gr.File(
                label="上傳 PDF 或 Excel 文件（.pdf, .xlsx, .xls）",
                file_types=[".pdf", ".xlsx", ".xls"],
                file_count="multiple",
            )
            print_all_checkbox = gr.Checkbox(
                label="在 Console 印出全部文本片段內容",
                value=config.PRINT_ALL_CHUNKS,
            )
            process_btn = gr.Button("開始處理文件", variant="primary")
            status_output = gr.Textbox(label="處理狀態", lines=4, interactive=False)
            all_chunks_box = gr.Textbox(
                label="已建立的全部文本片段內容",
                lines=16,
                interactive=False,
            )

            def on_process_click(file_paths, show_all):
                
                if not file_paths:
                    return "⚠️ 請先上傳至少一個 PDF 或 Excel 文件。", ""
                try:
                    t0 = time.time()
                    llm = models.get_llm()
                    state.vector_db = documents.setup_vector_db(file_paths, print_all_chunks=bool(show_all))
                    elapsed = time.time() - t0
                    file_list_str = "\n".join([f"• {name}" for name in state.processed_files])
                    chunks_display = (
                        ("\n\n" + "-" * 50 + "\n\n").join(state.all_chunk_texts)
                        if state.all_chunk_texts
                        else "無文本片段"
                    )
                    return (
                        f"✅ 處理完成（耗時 {elapsed:.1f} 秒），共 {len(state.all_chunk_texts)} 個片段！已載入：\n"
                        f"{file_list_str}\n\n請切換至「2. 問答查詢」分頁開始提問。"
                    ), chunks_display
                except Exception as e:
                    return f"❌ 處理失敗：{str(e)}", ""

            process_btn.click(
                on_process_click,
                inputs=[file_upload, print_all_checkbox],
                outputs=[status_output, all_chunks_box],
            )

        with gr.Tab("2. 問答查詢"):
            question_input = gr.Textbox(
                label="請輸入您的問題",
                placeholder="例如：大林 G 1 停機檢修的原因與減發容量是多少？",
                lines=2,
            )
            with gr.Row():
                fetch_k_slider = gr.Slider(
                    minimum=5,
                    maximum=40,
                    value=18,
                    step=1,
                    label="第一階段：向量粗檢索數量 Fetch-K（建議 15~25，確保不漏抓表格列）",
                )
                top_n_slider = gr.Slider(
                    minimum=1,
                    maximum=12,
                    value=5,
                    step=1,
                    label="第二階段：Rerank 精選數量 Top-N（送入 LLM 的高分片段數）",
                )
                top_p_slider = gr.Slider(
                    minimum=0.1,
                    maximum=1.0,
                    value=0.9,
                    step=0.05,
                    label="生成參數：Top-p 核心抽樣（預設 0.9，數值越低回答越收斂保守）",
                )
            with gr.Row():
                max_tokens_slider = gr.Slider(
                    minimum=256, maximum=16384, value=4096, step=256,
                    label="回答生成上限 Max new tokens",
                )
                context_slider = gr.Slider(
                    minimum=2048, maximum=32768, value=8192, step=1024,
                    label="上下文視窗 Num ctx",
                )
            decomp_checkbox = gr.Checkbox(
                label="啟用複合問題拆解（會多呼叫 LLM 2～3 次，單一問題請保持未勾選）",
                value=False,
            )
            submit_btn = gr.Button("送出問題", variant="primary")
            answer_output = gr.Textbox(label="回答結果", lines=10, interactive=False)
            full_sources_output = gr.Textbox(
                label="本次 Rerank 精選的完整本文片段（含精排分數與原向量名次對照）",
                lines=16,
                interactive=False,
            )

            def on_ask_click(question, fetch_k_val, top_n_val, top_p_val, max_tokens_val, context_val, use_decomp):
                if state.vector_db is None:
                    return "⚠️ 請先至「1. 文件上傳與處理」分頁上傳並處理文件！", ""
                if not question or not question.strip():
                    return "⚠️ 請先輸入問題。", ""
            
                if int(max_tokens_val) >= int(context_val):
                    return "⚠️ 上下文視窗需大於回答生成上限，才能容納問題與文件。", ""

                t0 = time.time()
                try:
                    llm = models.get_llm(
                        top_p=float(top_p_val),
                        max_new_tokens=int(max_tokens_val),
                        num_ctx=int(context_val),
                    )
                    doc_chain = rag.setup_combine_chain(llm)
                    answer, sources = rag.process_complex_question(
                        question.strip(),
                        state.vector_db,
                        doc_chain,
                        llm,
                        fetch_k=int(fetch_k_val),
                        top_n=int(top_n_val),
                        enable_decomposition=bool(use_decomp),
                    )
                    elapsed = time.time() - t0
                    clean_answer = answer.strip() if answer else ""
                    if not clean_answer:
                        clean_answer = "⚠️ 模型回傳空內容（可能因推理 token 達上限或上下文過長，請嘗試調高 max_new_tokens 或降低 Top-N / num_ctx）。"
            
                    final_text = (
                        f"回答：\n{clean_answer}\n\n"
                        f"⏱️ 處理耗時：{elapsed:.1f} 秒（模型: {config.MODEL_NAME}｜Top-p: {float(top_p_val):.2f}）"
                    )
                    sources_text = (
                        ("\n\n" + "-" * 50 + "\n\n").join(sources)
                        if sources
                        else "無檢索片段"
                    )
                    return final_text, sources_text
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    return f"❌ 查詢失敗：{type(e).__name__}: {e}", ""

            submit_btn.click(
                on_ask_click,
                inputs=[
                    question_input,
                    fetch_k_slider,
                    top_n_slider,
                    top_p_slider,
                    max_tokens_slider,
                    context_slider,
                    decomp_checkbox,
                ],
                outputs=[answer_output, full_sources_output],
            )

    return demo
