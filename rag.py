"""Retrieval, reranking, and answer synthesis."""
import json
import re

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

import config
import models
GENERAL_QA_PROMPT = """請只依據下方「文檔內容」以繁體中文精簡回答問題，勿自行推測。
規則：
1. 若文檔中完全沒有相關項目，請直接回覆：「文檔中未提供相關資訊」。
2. 若文檔有提到該項目但對應數值為空白、未填寫或註記「原始資料沒有，請人工填寫」，請直接據實說明未填寫與原表註記，切勿自行腦補或直接拒答。
3. 回答請簡潔條列，並附註檔案與頁碼/分頁；數值為 0 時請據實列出。
4. 回答「有哪些機組」、「某機組檢修原因/時間」或「單一機組減發容量」時，僅依據「類型: 機組檢修明細」，切勿將「類型: 統計小計/總計」的彙總項目當作機組。
5. 回答前，逐筆確認紀錄符合問題中的機組、檢修類型及時間條件。
6. 僅列出符合所有條件的紀錄。即使語意相關，條件不符的紀錄也須排除。
7. 若無法確認有符合條件的紀錄，請明確說明文檔未提供符合條件的資訊。

文檔內容：
{context}

問題：{input}
回答："""

DECOMPOSITION_PROMPT = """請判斷問題是否需拆成多個子問題。若不需要，is_complex 設為 false。
僅輸出 JSON：
{{"is_complex": false, "subquestions": []}}

問題：{question}"""

SYNTHESIS_PROMPT = """請依據下方子問題回答，以繁體中文精簡整合成最終回答：
原始問題：{original_question}
內容：
{subquestion_answers}
最終回答："""


def setup_combine_chain(llm: ChatOllama):
    """建立文件整合回答鏈，搭配自訂的 Rerank 檢索函式使用"""
    prompt = PromptTemplate.from_template(GENERAL_QA_PROMPT)
    return create_stuff_documents_chain(llm, prompt)


def retrieve_and_rerank(
    question: str,
    db: Chroma,
    fetch_k: int = 18,
    top_n: int = 5,
) -> list[Document]:
    """
    兩階段檢索 + Cross-Encoder Rerank：
    - 第一階段（粗檢索）：從向量庫取出 fetch_k 筆候選資料，確保相關的表格列不會漏掉。
    - 第二階段（精排 Rerank）：用 Cross-Encoder 計算 (問題, 候選片段) 相關分數，
      將最精準的前 top_n 筆排到最前面送給 LLM。
    """
    total_docs = db._collection.count()
    actual_fetch_k = min(max(fetch_k, top_n), max(total_docs, 1))

    candidates = db.similarity_search(question, k=actual_fetch_k)
    if not candidates:
        return []

    for orig_rank, doc in enumerate(candidates, start=1):
        doc.metadata["vector_rank"] = orig_rank

    pairs = [[question, doc.page_content] for doc in candidates]
    scores = models.reranker.predict(pairs)

    ranked = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)

    reranked_docs = []
    for new_rank, (doc, score) in enumerate(ranked[:top_n], start=1):
        doc.metadata["rerank_score"] = round(float(score), 4)
        doc.metadata["rerank_rank"] = new_rank
        reranked_docs.append(doc)

    return reranked_docs


def format_source_item(doc: Document) -> str:
    """輸出完整本文片段，並附上 Rerank 分數與名次變化"""
    source_file = doc.metadata.get("source_file", "未知文件")
    page = doc.metadata.get("page", "未知頁碼")
    r_rank = doc.metadata.get("rerank_rank", "-")
    v_rank = doc.metadata.get("vector_rank", "-")
    score = doc.metadata.get("rerank_score", "N/A")
    prefix = f"【精排 #{r_rank} (原向量 #{v_rank})｜分數: {score}｜{source_file}｜{page}】"
    return f"{prefix}\n{doc.page_content.strip()}"


def query_rag_with_rerank(
    question: str,
    db: Chroma,
    doc_chain,
    fetch_k: int = 18,
    top_n: int = 5,
) -> tuple[str, list[str]]:
    context_docs = retrieve_and_rerank(question, db, fetch_k=fetch_k, top_n=top_n)

    if config.DEBUG_MODE:
        print("\n" + "=" * 60)
        print(f"🔍 檢索問題：{question}")
        print(f"🎯 粗檢索 {fetch_k} 筆 ➔ Rerank 精選前 {len(context_docs)} 個本文片段：")
        for doc in context_docs:
            print(f"\n{format_source_item(doc)}")
        print("=" * 60 + "\n")

    if not context_docs:
        return "文檔中未提供相關資訊", []

    answer = doc_chain.invoke({"input": question, "context": context_docs}).strip()
    sources = [format_source_item(doc) for doc in context_docs]
    return answer, sources


def extract_json_object(text: str) -> dict | None:
    cleaned = re.sub(r"```json|```", "", text, flags=re.IGNORECASE).strip()
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def decompose_question(question: str, llm: ChatOllama) -> tuple[list[str], bool]:
    prompt = DECOMPOSITION_PROMPT.format(question=question)
    response = llm.invoke(prompt).content
    parsed = extract_json_object(response)

    if parsed:
        is_complex = bool(parsed.get("is_complex", False))
        raw_subs = parsed.get("subquestions", [])
        if isinstance(raw_subs, list):
            subs = [str(q).strip() for q in raw_subs if str(q).strip()]
            if is_complex and len(subs) > 1:
                return subs[:2], True
    return [question], False


def process_complex_question(
    question: str,
    db: Chroma,
    doc_chain,
    llm: ChatOllama,
    fetch_k: int = 18,
    top_n: int = 5,
    enable_decomposition: bool = False,
) -> tuple[str, list[str]]:
    if not enable_decomposition:
        ans, srcs = query_rag_with_rerank(question, db, doc_chain, fetch_k=fetch_k, top_n=top_n)
        return ans, list(dict.fromkeys(srcs))

    subquestions, is_complex = decompose_question(question, llm)
    if not is_complex or len(subquestions) <= 1:
        ans, srcs = query_rag_with_rerank(question, db, doc_chain, fetch_k=fetch_k, top_n=top_n)
        return ans, list(dict.fromkeys(srcs))

    sub_pairs = []
    ordered_sources = []

    for subq in subquestions:
        sub_ans, sub_srcs = query_rag_with_rerank(
            subq, db, doc_chain, fetch_k=fetch_k, top_n=top_n
        )
        sub_pairs.append((subq, sub_ans))
        ordered_sources.extend(sub_srcs)

    answers_text = "\n".join([f"- {q}：{a}" for q, a in sub_pairs])
    synth_prompt = SYNTHESIS_PROMPT.format(
        original_question=question,
        subquestion_answers=answers_text,
    )
    final_answer = llm.invoke(synth_prompt).content.strip()
    unique_sources = list(dict.fromkeys(ordered_sources))
    return final_answer, unique_sources


# ==========================================
# 4. Gradio 介面
