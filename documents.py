"""PDF/Excel ingestion and temporary Chroma vector database."""
import os
import re
import shutil
import tempfile

import openpyxl
import pandas as pd
import pymupdf as fitz
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
import models
import state
def cleanup_vector_db():
    """清理前一次建立的 Chroma 暫存資料夾。"""
    if state.vector_db is not None:
        try:
            state.vector_db._client._system.stop()
        except Exception:
            pass
        state.vector_db = None

    if state.current_db_dir and os.path.exists(state.current_db_dir):
        shutil.rmtree(state.current_db_dir, ignore_errors=True)
        state.current_db_dir = None

def load_pdf_docs(file_path: str, file_name: str) -> list[Document]:
    loader = PyMuPDFLoader(file_path)
    documents = loader.load()
    for doc in documents:
        raw_page = doc.metadata.get("page")
        page_display = f"第 {raw_page + 1} 頁" if isinstance(raw_page, int) else "未知頁碼"
        doc.metadata["source_file"] = file_name
        doc.metadata["page"] = page_display
    return documents


def load_excel_smart(file_path: str, file_name: str) -> list[Document]:
    """
    針對每日歲檢修機組概況表優化的 Excel 解析：
    1. 支援單頁多區塊表頭切換與合併儲存格向下補齊。
    2. 小計/總計列改用「彙總項目」呈現且不改動表頭/分類，並在遇到小計/總計或新表頭時重置累計數值。
    3. 假日檢修僅輸出有數值的日期減發容量，並將「完成項目」拆分為獨立片段。
    """
    docs = []
    wb_val = openpyxl.load_workbook(file_path, data_only=True)
    wb_frm = openpyxl.load_workbook(file_path, data_only=False)

    for sheet_name in wb_val.sheetnames:
        ws_v = wb_val[sheet_name]
        ws_f = wb_frm[sheet_name]

        raw_rows = []
        for r in range(1, ws_v.max_row + 1):
            vals = [ws_v.cell(r, c).value for c in range(1, ws_v.max_column + 1)]
            frms = [ws_f.cell(r, c).value for c in range(1, ws_f.max_column + 1)]
            if any(v is not None and str(v).strip() != "" for v in vals):
                raw_rows.append((r, vals, frms))

        if not raw_rows:
            continue

        # 擷取第一個表頭列之前的報表標題與備註
        first_header_pos = None
        for idx, (_, vals, _) in enumerate(raw_rows):
            joined = " ".join(str(v).strip() for v in vals if v is not None and str(v).strip())
            if (
                "機組別" in joined
                or "台電機組" in joined
                or "民營機組" in joined
            ) and "減發容量" in joined:
                first_header_pos = idx
                break

        header_notes = []
        scan_limit = first_header_pos if first_header_pos is not None else min(3, len(raw_rows))
        for _, vals, _ in raw_rows[:scan_limit]:
            for v in vals:
                if v is not None and str(v).strip():
                    s = str(v).strip()
                    if s not in header_notes:
                        header_notes.append(s)
        report_context = "｜".join(header_notes) if header_notes else sheet_name

        current_headers = None
        current_category = None
        section_numeric_values = []
        in_completed_section = False
        item_counter = 0

        for excel_row_num, vals, frms in raw_rows:
            first_col_str = str(vals[0]).strip() if vals[0] is not None else ""

            # 1. 「完成項目:」區塊獨立成片段
            if "完成項目" in first_col_str or in_completed_section:
                in_completed_section = True
                current_headers = None
                for v in vals:
                    if v is not None and str(v).strip():
                        item_counter += 1
                        row_type = "已完成項目"
                        meta_info = f"類型: {row_type} | 報表: {report_context} | 分頁: {sheet_name}"
                        content = f"【{meta_info}】\n完成項目說明: {str(v).strip()}"
                        docs.append(
                            Document(
                                page_content=content,
                                metadata={
                                    "source_file": file_name,
                                    "page": f"{sheet_name} (第{item_counter}筆)",
                                    "row_type": row_type,
                                    "is_summary": False,
                                    "excel_row": excel_row_num,
                                    "is_excel": True,
                                },
                            )
                        )
                continue

            row_joined = " ".join(str(v).strip() for v in vals if v is not None and str(v).strip())

            # 2. 動態辨識新的區塊表頭列
            if (
                "機組別" in row_joined
                or "台電機組" in row_joined
                or "民營機組" in row_joined
            ) and "減發容量" in row_joined:
                current_headers = [
                    str(v).strip() if v is not None and str(v).strip() else f"欄位_{i + 1}"
                    for i, v in enumerate(vals)
                ]
                if current_headers[0] in ["台電機組", "民營機組"]:
                    current_category = current_headers[0]
                section_numeric_values = []
                continue

            if current_headers is None:
                continue

            # 3. 統計小計/總計列：絕不改動 current_headers 與 current_category
            is_summary = any(k in row_joined for k in ["小計", "總計", "合計"])

            if is_summary:
                item_counter += 1
                summary_label = first_col_str
                if not summary_label:
                    for v in vals[1:]:
                        if v is not None and str(v).strip():
                            summary_label = str(v).strip()
                            break
                summary_label = summary_label or "彙總項目"

                details = [f"彙總項目: {summary_label}"]
                if current_category:
                    details.append(f"所屬區塊: {current_category}")

                for idx, col_name in enumerate(current_headers):
                    if idx == 0 or idx >= len(vals):
                        continue
                    val = vals[idx]
                    frm = frms[idx] if idx < len(frms) else None

                    if val is not None and str(val).strip() != "":
                        val_str = str(val).strip()
                        try:
                            val_str = f"{float(val_str):g}"
                        except ValueError:
                            pass
                        details.append(f"{col_name}: {val_str}")
                    elif isinstance(frm, str) and frm.startswith("=") and section_numeric_values:
                        calc_sum = round(sum(section_numeric_values), 4)
                        details.append(f"{col_name}(公式未快取參考): {calc_sum:g}")

                # 小計/總計後清空累計，避免跨區段污染
                section_numeric_values = []

                meta_info = f"類型: 統計小計/總計 | 報表: {report_context} | 分頁: {sheet_name}"
                text_content = f"【{meta_info}】\n" + " ； ".join(details)
                docs.append(
                    Document(
                        page_content=text_content,
                        metadata={
                            "source_file": file_name,
                            "page": f"{sheet_name} (第{item_counter}筆)",
                            "row_type": "統計小計/總計",
                            "is_summary": True,
                            "category": current_category or "",
                            "excel_row": excel_row_num,
                            "is_excel": True,
                        },
                    )
                )
                continue

            # 4. 一般明細列：安全更新合併儲存格分類
            if first_col_str and first_col_str not in ["類別", "檢修別"]:
                current_category = first_col_str

            item_counter += 1
            details = []
            if current_category:
                details.append(f"類別/對象: {current_category}")

            is_holiday_sheet = any(
                col_name in ["預計開始", "預計完成", "實際完成"] for col_name in current_headers
            )
            date_col_pattern = r"^\d{1,2}/\d{1,2}$"

            for idx, col_name in enumerate(current_headers):
                if idx >= len(vals):
                    continue
                val = vals[idx]
                if val is None or str(val).strip() == "":
                    continue

                val_str = str(val).strip()
                if is_holiday_sheet and re.match(date_col_pattern, col_name):
                    try:
                        num_d = float(val_str)
                        details.append(f"{col_name}減發容量(萬瓩): {num_d:g}")
                    except ValueError:
                        details.append(f"{col_name}: {val_str}")
                    continue

                if "減發容量" in col_name:
                    try:
                        num_val = float(val_str)
                        details.append(f"{col_name}: {num_val:g}")
                        section_numeric_values.append(num_val)
                    except ValueError:
                        details.append(f"{col_name}: {val_str}")
                else:
                    details.append(f"{col_name}: {val_str}")

            if not details:
                continue

            meta_info = f"類型: 機組檢修明細 | 報表: {report_context} | 分頁: {sheet_name}"
            text_content = f"【{meta_info}】\n" + " ； ".join(details)

            docs.append(
                Document(
                    page_content=text_content,
                    metadata={
                        "source_file": file_name,
                        "page": f"{sheet_name} (第{item_counter}筆)",
                        "row_type": "機組檢修明細",
                        "is_summary": False,
                        "category": current_category or "",
                        "excel_row": excel_row_num,
                        "is_excel": True,
                    },
                )
            )

    return docs


def setup_vector_db(file_paths: list[str], print_all_chunks: bool = config.PRINT_ALL_CHUNKS):
    
    cleanup_vector_db()

    all_docs = []
    excel_docs = []
    loaded_names = []

    for file_path in file_paths:
        file_name = os.path.basename(file_path)
        file_ext = os.path.splitext(file_name)[1].lower()
        try:
            if file_ext == ".pdf":
                print(f"📄 處理 PDF 文件: {file_name}")
                all_docs.extend(load_pdf_docs(file_path, file_name))
                loaded_names.append(file_name)
            elif file_ext in [".xlsx", ".xls"]:
                print(f"📊 處理 Excel 文件: {file_name}")
                excel_docs.extend(load_excel_smart(file_path, file_name))
                loaded_names.append(file_name)
            else:
                print(f"⚠️ 不支援的檔案格式: {file_name}")
        except Exception as e:
            print(f"❌ 處理 {file_name} 時出錯: {str(e)}")

    split_docs = []
    if all_docs:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=350,
            chunk_overlap=60,
            separators=["\n\n", "\n第", "\n", "。", "；", "，", " ", ""],
        )
        split_docs = text_splitter.split_documents(all_docs)

    # Excel 每列保持完整獨立片段，不進行二次字元切分
    final_docs = split_docs + excel_docs
    print(f"🧩 共產生 {len(final_docs)} 個文本片段")

    formatted_chunks = []
    for i, chunk in enumerate(final_docs, start=1):
        src = chunk.metadata.get("source_file", "未知文件")
        pg = chunk.metadata.get("page", "未知頁碼")
        formatted_item = f"【片段 #{i}/{len(final_docs)}｜{src}｜{pg}】\n{chunk.page_content.strip()}"
        formatted_chunks.append(formatted_item)

    state.all_chunk_texts[:] = formatted_chunks

    if print_all_chunks and formatted_chunks:
        print("\n" + "=" * 60)
        print(f"📋 向量庫全部 {len(formatted_chunks)} 個文本片段內容：")
        for item in formatted_chunks:
            print(f"\n{item}")
        print("=" * 60 + "\n")

    if not final_docs:
        raise ValueError("沒有可用的文本內容可建立向量資料庫，請確認檔案內容是否為空。")

    new_db_dir = tempfile.mkdtemp(prefix="chroma_rag_")
    db = Chroma.from_documents(final_docs, models.embeddings, persist_directory=new_db_dir)
    state.current_db_dir = new_db_dir
    state.processed_files[:] = loaded_names
    return db


# ==========================================
# 3. 兩階段檢索 + Cross-Encoder Rerank 核心邏輯
