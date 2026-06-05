"""
RAG 服務模組 - 負責 PDF 解析、結構感知切片、嵌入向量生成與向量相似度搜尋。

PDF 解析使用 Marker (marker-pdf) 進行高品質的版面分析與文字/圖片/表格擷取。
切片策略採用「結構感知切片」，以 Markdown 標題層級作為分割依據，
保留章節之間的父子關係（section_hierarchy），使 RAG 檢索結果具備上下文。

支援的嵌入模型：
- gemini-embedding-2：透過 Google Gemini API 生成嵌入向量
- jinaai/jina-clip-v2：透過 HuggingFace transformers 生成嵌入向量

向量與切片資料儲存於 ./vector_store/{notebook_id}/ 目錄下。
"""

import os
# 僅在 Windows 下禁用 GPU，WSL2 (Linux) 啟用 GPU 以進行 RTX 5060 Ti Blackwell 加速
if os.name == "nt":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OPENCV_OPENCL_DEVICE"] = "disabled"
try:
    import cv2
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(0)
except ImportError:
    pass

# ===== Monkey Patch for HuggingFace Transformers Compatibility =====
try:
    import sys
    import os
    from dataclasses import dataclass

    @dataclass
    class QuantizedCacheConfig:
        backend: str = "quanto"
        nbits: int = 4
        axis_key: int = 0
        axis_value: int = 0

    def apply_my_monkey_patch(module):
        # 1. Ensure QuantizedCacheConfig exists in the transformers module dict
        module.QuantizedCacheConfig = QuantizedCacheConfig
        
        # 2. Ensure cache_utils sub-module also has it
        cache_utils = sys.modules.get("transformers.cache_utils")
        if cache_utils:
            cache_utils.QuantizedCacheConfig = QuantizedCacheConfig
        else:
            try:
                import transformers.cache_utils
                transformers.cache_utils.QuantizedCacheConfig = QuantizedCacheConfig
            except Exception:
                pass

        # 3. Ensure Cache / DynamicCache have _seen_tokens attribute (deprecated in newer transformers)
        try:
            from transformers.cache_utils import Cache, DynamicCache
            if not hasattr(Cache, "_seen_tokens"):
                @property
                def _seen_tokens(self):
                    try:
                        return self.get_seq_length()
                    except Exception:
                        return getattr(self, "_my_seen_tokens", 0)

                @_seen_tokens.setter
                def _seen_tokens(self, val):
                    self._my_seen_tokens = val

                @property
                def seen_tokens(self):
                    try:
                        return self.get_seq_length()
                    except Exception:
                        return getattr(self, "_my_seen_tokens", 0)

                @seen_tokens.setter
                def seen_tokens(self, val):
                    self._my_seen_tokens = val

                Cache._seen_tokens = _seen_tokens
                Cache.seen_tokens = seen_tokens

            if not hasattr(DynamicCache, "_seen_tokens"):
                @property
                def _seen_tokens(self):
                    try:
                        return self.get_seq_length()
                    except Exception:
                        return getattr(self, "_my_seen_tokens", 0)

                @_seen_tokens.setter
                def _seen_tokens(self, val):
                    self._my_seen_tokens = val

                @property
                def seen_tokens(self):
                    try:
                        return self.get_seq_length()
                    except Exception:
                        return getattr(self, "_my_seen_tokens", 0)

                @seen_tokens.setter
                def seen_tokens(self, val):
                    self._my_seen_tokens = val

                DynamicCache._seen_tokens = _seen_tokens
                DynamicCache.seen_tokens = seen_tokens
        except Exception:
            pass

    import transformers
    import transformers.utils
    
    # Apply initial patch
    apply_my_monkey_patch(transformers)
    
    # Wrap direct_transformers_import to patch any future reloads of transformers
    original_direct_transformers_import = transformers.utils.direct_transformers_import

    def patched_direct_transformers_import(path, file="__init__.py"):
        module = original_direct_transformers_import(path, file)
        apply_my_monkey_patch(module)
        return module

    transformers.utils.direct_transformers_import = patched_direct_transformers_import
except Exception:
    pass
# ===================================================================

import re
import json
import base64
import shutil
import logging
import io
from typing import Optional

import numpy as np

import notebook_logger

logger = logging.getLogger(__name__)

# ========== 延遲初始化的模型客戶端（模組級別單例） ==========

_gemini_client = None
_ollama_client = None
_marker_converter = None
_jina_clip_model = None
_qwen_embedding_model = None
_qwen_reranker_model = None
_qwen_reranker_failed = False

USE_RERANKER = True
RERANKER_MODEL_PATH = "BAAI/bge-reranker-v2-m3"


def _get_gemini_client():
    """
    延遲初始化並取得 Google Gemini API 客戶端（單例模式）。
    API 金鑰從環境變數 GEMINI_API_KEY 讀取。
    """
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        _gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    return _gemini_client


def _get_ollama_client():
    """
    延遲初始化並取得 Ollama OpenAI 相容 API 客戶端（單例模式）。
    連線至 Ollama 服務。
    """
    global _ollama_client
    if _ollama_client is None:
        import openai
        from ollama_helper import get_ollama_base_url
        base_url = get_ollama_base_url()
        base_url_v1 = base_url.rstrip("/") + "/v1"
        logger.info(f"Ollama OpenAI API 連線網址: {base_url_v1}")
        _ollama_client = openai.OpenAI(
            base_url=base_url_v1, api_key="ollama"
        )
    return _ollama_client


def _get_marker_converter(notebook_id: str = None):
    """
    延遲初始化並取得 Marker PDF 轉換器（單例模式）。
    首次呼叫時會下載並載入 Surya 模型（約 2-3 GB），後續使用快取。
    """
    global _marker_converter
    if _marker_converter is None:
        msg_init = "正在初始化 Marker PDF 轉換器..."
        logger.info(msg_init)
        if notebook_id:
            notebook_logger.log_event(notebook_id, "INFO", msg_init)

        # 檢測顯卡與 VRAM/RAM 載入狀態
        import torch
        cuda_disabled = os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        if cuda_disabled or not torch.cuda.is_available():
            msg_device = "警告：因 CUDA 算力與 PyTorch 版本衝突或設定禁用，模型將導入至系統記憶體 (RAM) 中執行（推論速度將稍慢）。"
        else:
            msg_device = f"成功：偵測到相容 CUDA 設備 {torch.cuda.get_device_name(0)}，模型將導入至顯示記憶體 (VRAM) 中執行。"
        logger.info(msg_device)
        if notebook_id:
            notebook_logger.log_event(notebook_id, "INFO", msg_device)

        msg_model_load = "正在加載 Surya 模型群：(1) Layout 佈局偵測模型, (2) Text Detection 文字偵測模型, (3) OCR Text Recognition 文字識別模型, (4) Table Recognition 表格識別模型。首次執行時將自動下載模型權重（約 2-3 GB），請耐心等候..."
        logger.info(msg_model_load)
        if notebook_id:
            notebook_logger.log_event(notebook_id, "INFO", msg_model_load)

        from marker.converters.pdf import PdfConverter
        from marker.models import create_model_dict
        from marker.config.parser import ConfigParser

        config = {
            "output_format": "markdown",
        }
        config_parser = ConfigParser(config)
        _marker_converter = PdfConverter(
            config=config_parser.generate_config_dict(),
            artifact_dict=create_model_dict(),
            processor_list=config_parser.get_processors(),
            renderer=config_parser.get_renderer(),
        )
        msg_done = "Marker PDF 轉換器初始化與模型群載入完成！"
        logger.info(msg_done)
        if notebook_id:
            notebook_logger.log_event(notebook_id, "SUCCESS", msg_done)

        # 實時檢測並驗證模型實際載入的硬體裝置
        try:
            device_infos = []
            for k, v in _marker_converter.artifact_dict.items():
                if k == "llm_service":
                    continue
                # 獲取底層 PyTorch 模型的 device
                if hasattr(v, "model") and hasattr(v.model, "device"):
                    device_infos.append(f"{k} -> {v.model.device}")
                elif hasattr(v, "foundation_predictor") and hasattr(v.foundation_predictor, "model") and hasattr(v.foundation_predictor.model, "device"):
                    device_infos.append(f"{k} -> {v.foundation_predictor.model.device}")
            if device_infos:
                msg_verify = "【硬體裝置驗證】Marker 子模型載入裝置: " + ", ".join(device_infos)
                logger.info(msg_verify)
                if notebook_id:
                    notebook_logger.log_event(notebook_id, "SUCCESS", msg_verify)
        except Exception as ve:
            logger.warning(f"無法驗證 Marker 模型載入裝置: {ve}")
    return _marker_converter


# ========== 向量儲存目錄 ==========

VECTOR_STORE_DIR = "./vector_store"


# ========== PDF 解析（使用 Marker） ==========

def parse_pdf_with_marker(pdf_path: str, notebook_id: str = None) -> dict:
    """
    使用 Marker 解析 PDF 檔案，輸出結構化 Markdown 與擷取的圖片。

    參數:
        pdf_path: PDF 檔案路徑
        notebook_id: 筆記本的唯一識別碼（可選，用於日誌記錄）

    回傳:
        {"markdown": str, "images": dict[str, PIL.Image]}
    """
    try:
        converter = _get_marker_converter(notebook_id)
        
        msg_start = f"Marker 正在解析 PDF: {os.path.basename(pdf_path)}..."
        logger.info(msg_start)
        if notebook_id:
            notebook_logger.log_event(notebook_id, "INFO", msg_start)

        msg_step = "佈局分析中 (Recognizing layout & Detecting bboxes)..."
        logger.info(msg_step)
        if notebook_id:
            notebook_logger.log_event(notebook_id, "INFO", msg_step)

        rendered = converter(pdf_path)

        markdown_text = rendered.markdown
        images = rendered.images  # dict: image_id -> PIL Image

        msg_end = f"Marker 解析完成：{os.path.basename(pdf_path)}，Markdown 長度={len(markdown_text)}，圖片數={len(images)}"
        logger.info(msg_end)
        if notebook_id:
            notebook_logger.log_event(notebook_id, "SUCCESS", msg_end)
        return {"markdown": markdown_text, "images": images or {}}
    except Exception as e:
        msg_err = f"Marker 解析 PDF 失敗：{os.path.basename(pdf_path)}，錯誤：{e}"
        logger.error(msg_err)
        if notebook_id:
            notebook_logger.log_event(notebook_id, "ERROR", msg_err)
        return {"markdown": "", "images": {}}


# ========== 結構感知切片 ==========

# Markdown 標題的正則表達式
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

# Markdown 圖片引用的正則表達式
_IMAGE_REF_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")

# Markdown 表格的正則表達式（至少有一行包含 | 分隔的表頭和分隔線）
_TABLE_LINE_RE = re.compile(r"^\|.+\|$")
_TABLE_SEP_RE = re.compile(r"^\|[\s\-:|]+\|$")


def _pil_image_to_base64(pil_image) -> tuple[str, str]:
    """將 PIL Image 轉為 base64 字串與副檔名。"""
    buf = io.BytesIO()
    fmt = "PNG"
    pil_image.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return b64, "png"


def _extract_tables(text: str) -> list[tuple[int, int, str]]:
    """
    從文字中偵測 Markdown 表格區塊，回傳 (start_pos, end_pos, table_text) 列表。
    """
    tables = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        # 尋找表頭行（包含 |）
        if _TABLE_LINE_RE.match(lines[i].strip()):
            # 檢查下一行是否為分隔線
            if i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1].strip()):
                start = i
                end = i + 2
                # 繼續讀取表格內容行
                while end < len(lines) and _TABLE_LINE_RE.match(lines[end].strip()):
                    end += 1
                table_text = "\n".join(lines[start:end])
                # 計算在原始文字中的字元位置
                start_pos = sum(len(l) + 1 for l in lines[:start])
                end_pos = sum(len(l) + 1 for l in lines[:end])
                tables.append((start_pos, end_pos, table_text))
                i = end
                continue
        i += 1
    return tables


def structure_aware_chunk(
    markdown: str,
    images: dict,
    max_chunk_size: int = 1500,
    min_chunk_size: int = 100,
) -> list[dict]:
    """
    結構感知切片：以 Markdown 標題層級作為主要分割依據。

    演算法：
    1. 以標題行 (# ~ ######) 切割文件為「章節」
    2. 每個章節記錄完整的標題路徑 (section_hierarchy)
    3. 章節過長時，以段落邊界 (\\n\\n) 做次級分割
    4. 表格獨立為 chunk_type="table"
    5. 圖片引用解析後綁定到對應 chunk

    參數:
        markdown: Marker 輸出的 Markdown 文本
        images: Marker 擷取的圖片字典 {image_id: PIL.Image}
        max_chunk_size: 單一 chunk 的最大字元數
        min_chunk_size: 最小字元數（太短的 chunk 會與前一個合併）

    回傳:
        結構化 chunk 列表
    """
    if not markdown or not markdown.strip():
        return []

    chunks = []

    # 第一步：按標題行切割為章節
    sections = _split_by_headings(markdown)

    # 第二步：維護標題層級堆疊
    heading_stack = []  # [(level, title), ...]

    for section in sections:
        heading_level = section.get("level", 0)
        heading_title = section.get("title", "")
        content = section.get("content", "").strip()

        # 更新標題堆疊
        if heading_level > 0 and heading_title:
            # 移除同級或更低層級的標題
            while heading_stack and heading_stack[-1][0] >= heading_level:
                heading_stack.pop()
            heading_stack.append((heading_level, heading_title))

        # 建立當前章節的層級路徑
        hierarchy = [title for _, title in heading_stack]

        if not content and not heading_title:
            continue

        # 完整的章節文字（含標題）
        section_text = ""
        if heading_title:
            section_text = f"{'#' * heading_level} {heading_title}\n\n"
        section_text += content

        if not section_text.strip():
            continue

        # 第三步：處理章節內的表格和圖片
        section_chunks = _split_section_content(
            section_text, hierarchy, heading_title, images,
            max_chunk_size, min_chunk_size
        )
        chunks.extend(section_chunks)

    # 如果完全沒有標題結構，fallback 為段落分割
    if not chunks and markdown.strip():
        chunks = _fallback_paragraph_chunk(markdown, images, max_chunk_size)

    return chunks


def _split_by_headings(markdown: str) -> list[dict]:
    """
    以 Markdown 標題行切割文件為章節列表。

    回傳:
        [{"level": int, "title": str, "content": str}, ...]
    """
    sections = []
    lines = markdown.split("\n")
    current_section = {"level": 0, "title": "", "content": ""}

    for line in lines:
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            # 儲存前一個章節
            if current_section["content"].strip() or current_section["title"]:
                sections.append(current_section)
            # 開始新章節
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            current_section = {"level": level, "title": title, "content": ""}
        else:
            current_section["content"] += line + "\n"

    # 儲存最後一個章節
    if current_section["content"].strip() or current_section["title"]:
        sections.append(current_section)

    return sections


def _split_section_content(
    section_text: str,
    hierarchy: list[str],
    heading: str,
    images: dict,
    max_chunk_size: int,
    min_chunk_size: int,
) -> list[dict]:
    """
    將單一章節的內容分割為 chunks，識別表格和圖片。
    """
    chunks = []

    # 先找出所有圖片引用
    image_refs = _IMAGE_REF_RE.findall(section_text)

    # 檢查是否有綁定的圖片
    bound_images = {}
    for alt_text, img_path in image_refs:
        # 從 images dict 中尋找匹配的圖片
        img_filename = os.path.basename(img_path)
        for img_id, pil_img in images.items():
            if img_id == img_filename or img_id == img_path or img_path.endswith(img_id):
                bound_images[img_path] = (pil_img, alt_text)
                break

    # 檢測表格區塊
    tables = _extract_tables(section_text)

    if len(section_text) <= max_chunk_size and not tables:
        # 章節足夠小，直接作為一個 chunk
        chunk = _create_chunk(section_text, "text", hierarchy, heading, bound_images)
        if chunk["text"].strip():
            chunks.append(chunk)
    elif tables:
        # 有表格的章節：將表格獨立出來
        last_end = 0
        for tbl_start, tbl_end, tbl_text in tables:
            # 表格前的文字
            before_text = section_text[last_end:tbl_start].strip()
            if before_text:
                chunks.extend(_split_text_by_paragraphs(
                    before_text, hierarchy, heading, bound_images, max_chunk_size, min_chunk_size
                ))
            # 表格本身
            tbl_chunk = _create_chunk(tbl_text, "table", hierarchy, heading, {})
            if tbl_chunk["text"].strip():
                chunks.append(tbl_chunk)
            last_end = tbl_end

        # 表格後的文字
        after_text = section_text[last_end:].strip()
        if after_text:
            chunks.extend(_split_text_by_paragraphs(
                after_text, hierarchy, heading, bound_images, max_chunk_size, min_chunk_size
            ))
    else:
        # 章節太長，以段落邊界分割
        chunks.extend(_split_text_by_paragraphs(
            section_text, hierarchy, heading, bound_images, max_chunk_size, min_chunk_size
        ))

    return chunks


def _split_text_by_paragraphs(
    text: str,
    hierarchy: list[str],
    heading: str,
    bound_images: dict,
    max_chunk_size: int,
    min_chunk_size: int,
) -> list[dict]:
    """以段落邊界（\\n\\n）分割過長的文字。"""
    chunks = []
    paragraphs = re.split(r"\n{2,}", text)
    current_text = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current_text) + len(para) + 2 <= max_chunk_size:
            current_text += ("\n\n" if current_text else "") + para
        else:
            if current_text.strip():
                chunk = _create_chunk(current_text, "text", hierarchy, heading, bound_images)
                chunks.append(chunk)
            current_text = para

    if current_text.strip():
        # 若最後一段太短，嘗試與前一個合併
        if len(current_text) < min_chunk_size and chunks:
            prev = chunks[-1]
            merged = prev["text"] + "\n\n" + current_text
            if len(merged) <= max_chunk_size * 1.5:
                prev["text"] = merged
                prev["char_count"] = len(merged)
            else:
                chunk = _create_chunk(current_text, "text", hierarchy, heading, bound_images)
                chunks.append(chunk)
        else:
            chunk = _create_chunk(current_text, "text", hierarchy, heading, bound_images)
            chunks.append(chunk)

    return chunks


def _create_chunk(
    text: str,
    chunk_type: str,
    hierarchy: list[str],
    heading: str,
    bound_images: dict,
) -> dict:
    """
    建立標準化的 chunk 字典。

    參數:
        text: chunk 文字內容
        chunk_type: "text" | "table" | "image"
        hierarchy: 標題層級路徑
        heading: 最近的標題名稱
        bound_images: 此 chunk 中引用的圖片 {img_path: (PIL.Image, alt_text)}
    """
    chunk = {
        "text": text.strip(),
        "chunk_type": chunk_type,
        "section_hierarchy": list(hierarchy),
        "heading": heading or "",
        "has_image": False,
        "image_base64": None,
        "image_ext": None,
        "char_count": len(text.strip()),
    }

    # 檢查文字中是否包含圖片引用，並綁定第一張圖片
    if bound_images:
        for img_path, (pil_img, alt_text) in bound_images.items():
            if img_path in text or any(ref_path in text for _, ref_path in _IMAGE_REF_RE.findall(text)):
                try:
                    b64, ext = _pil_image_to_base64(pil_img)
                    chunk["has_image"] = True
                    chunk["image_base64"] = b64
                    chunk["image_ext"] = ext
                    if chunk_type == "text":
                        chunk["chunk_type"] = "image"
                except Exception as e:
                    logger.warning(f"圖片轉 base64 失敗：{e}")
                break

    return chunk


def _fallback_paragraph_chunk(
    markdown: str,
    images: dict,
    max_chunk_size: int,
) -> list[dict]:
    """
    當文件沒有標題結構時的 fallback 策略：
    以段落邊界分割，圖片獨立為 chunk。
    """
    # 先處理圖片
    bound_images = {}
    for alt_text, img_path in _IMAGE_REF_RE.findall(markdown):
        img_filename = os.path.basename(img_path)
        for img_id, pil_img in images.items():
            if img_id == img_filename or img_id == img_path or img_path.endswith(img_id):
                bound_images[img_path] = (pil_img, alt_text)
                break

    return _split_text_by_paragraphs(
        markdown, [], "", bound_images, max_chunk_size, min_chunk_size=100
    )


# ========== 舊版相容：純文字切片（用於非 PDF 檔案） ==========

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[dict]:
    """
    將純文字分割為具有重疊區域的小塊。
    回傳為字典列表以相容多模態資料結構。
    """
    if not text or not text.strip():
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk_str = text[start:end].strip()
        if chunk_str:
            chunks.append({
                "text": chunk_str,
                "chunk_type": "text",
                "section_hierarchy": [],
                "heading": "",
                "has_image": False,
                "image_base64": None,
                "image_ext": None,
                "char_count": len(chunk_str),
            })
        start += chunk_size - overlap

    return chunks


def generate_embeddings(chunks: list[dict], model: str, notebook_id: str = None) -> tuple[np.ndarray, int]:
    """
    為多模態文字區塊生成嵌入向量。
    """
    # 支援 Qwen/Qwen3-VL-Embedding-2B 本地嵌入模型

    if not chunks:
        return np.array([]), 0

    embeddings = []
    total_tokens = 0

    if "gemini" in model.lower():
        from google.genai import types
        client = _get_gemini_client()
        batch_size = 20

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            for chunk_dict in batch:
                try:
                    contents_list = []
                    text_content = chunk_dict.get("text", "")
                    if text_content:
                        contents_list.append(types.Part.from_text(text=text_content))

                    if chunk_dict.get("image_base64"):
                        image_data = base64.b64decode(chunk_dict["image_base64"])
                        mime_type = f"image/{chunk_dict.get('image_ext', 'png')}"
                        if mime_type == "image/jpg":
                            mime_type = "image/jpeg"
                        contents_list.append(types.Part.from_bytes(data=image_data, mime_type=mime_type))

                    response = client.models.embed_content(
                        model=model,
                        contents=contents_list,
                        config=types.EmbedContentConfig(output_dimensionality=768),
                    )
                    embeddings.append(response.embeddings[0].values)
                    total_tokens += len(text_content) // 2
                except Exception as e:
                    logger.error(f"Gemini 嵌入生成失敗：{e}")
                    embeddings.append([0.0] * 768)

    elif "qwen3-vl-embedding" in model.lower():
        from sentence_transformers import SentenceTransformer
        import torch

        global _qwen_embedding_model
        if _qwen_embedding_model is None:
            model_path = "Qwen/Qwen3-VL-Embedding-2B"
            msg_load = f"正在本地載入 Qwen3 VL Embedding 模型: {model_path}..."
            logger.info(msg_load)
            if notebook_id:
                notebook_logger.log_event(notebook_id, "INFO", msg_load)
            try:
                _qwen_embedding_model = SentenceTransformer(
                    model_path,
                    trust_remote_code=True,
                    model_kwargs={"torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32},
                    device="cpu"
                )
                _qwen_embedding_model.eval()
                msg_done = "Qwen3 VL Embedding 模型加載與初始化完成！"
                logger.info(msg_done)
                if notebook_id:
                    notebook_logger.log_event(notebook_id, "SUCCESS", msg_done)
            except Exception as e:
                logger.error(f"Qwen3 VL Embedding 模型載入失敗：{e}")
                if notebook_id:
                    notebook_logger.log_event(notebook_id, "ERROR", f"Qwen3 VL Embedding 模型載入失敗：{e}")
                return np.array([]), 0

        # 動態轉移模型到 GPU 加速
        cuda_disabled = os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        use_cuda = torch.cuda.is_available() and not cuda_disabled
        if use_cuda:
            try:
                logger.info("Qwen3 VL Embedding 開始編碼，將模型搬移至 GPU (CUDA) 加速...")
                _qwen_embedding_model.to("cuda")
            except Exception as te:
                logger.warning(f"將 Qwen3 VL Embedding 搬移至 GPU 失敗，將在 CPU 上推論: {te}")
                use_cuda = False

        try:
            for chunk_dict in chunks:
                try:
                    text_content = chunk_dict.get("text", "")
                    with torch.no_grad():
                        emb = _qwen_embedding_model.encode([text_content])
                        emb = emb[0]
                    embeddings.append(emb.astype(np.float32))
                    total_tokens += len(text_content) // 2
                except Exception as e:
                    logger.error(f"Qwen3 VL Embedding 單個切片編碼失敗：{e}")
                    embeddings.append(np.zeros(2048, dtype=np.float32))
        finally:
            if use_cuda:
                try:
                    logger.info("Qwen3 VL Embedding 編碼完成，將模型移回 CPU 並清理 CUDA 快取...")
                    _qwen_embedding_model.to("cpu")
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception as te:
                    logger.warning(f"移回 Qwen3 VL Embedding 至 CPU 失敗: {te}")

    elif "jina-clip" in model.lower():
        # 使用 transformers 載入
        from transformers import AutoModel
        import torch
        from PIL import Image as PILImage

        global _jina_clip_model
        if '_jina_clip_model' not in globals() or _jina_clip_model is None:
            msg_load = f"正在本地載入 Jina CLIP 模型: {model}..."
            logger.info(msg_load)
            if notebook_id:
                notebook_logger.log_event(notebook_id, "INFO", msg_load)
            try:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                cuda_disabled = os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
                if cuda_disabled or device == "cpu":
                    msg_dev = "提示：由於 CUDA 算力與 PyTorch 版本衝突或設定禁用，Jina CLIP 模型將載入至系統記憶體 (RAM) 中推論。"
                else:
                    msg_dev = f"提示：Jina CLIP 模型已載入至顯示記憶體 (VRAM) 中推論。使用設備: {torch.cuda.get_device_name(0)}"
                logger.info(msg_dev)
                if notebook_id:
                    notebook_logger.log_event(notebook_id, "INFO", msg_dev)

                # 預設載入到 CPU (device_map=None) 以便後續動態 to("cuda") 與 to("cpu") 切換
                _jina_clip_model = AutoModel.from_pretrained(
                    model,
                    trust_remote_code=True,
                    torch_dtype=torch.float16 if (torch.cuda.is_available() and not cuda_disabled) else torch.float32,
                    device_map=None
                )
                _jina_clip_model.to("cpu")
                _jina_clip_model.eval()

                msg_done = "Jina CLIP 模型加載與初始化完成！"
                logger.info(msg_done)
                if notebook_id:
                    notebook_logger.log_event(notebook_id, "SUCCESS", msg_done)
            except Exception as e:
                logger.error(f"模型載入失敗：{e}")
                if notebook_id:
                    notebook_logger.log_event(notebook_id, "ERROR", f"模型載入失敗：{e}")
                return np.array([]), 0

        # 動態轉移模型到 GPU 加速
        import torch
        cuda_disabled = os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        use_cuda = torch.cuda.is_available() and not cuda_disabled
        if use_cuda:
            try:
                logger.info("Jina CLIP 開始編碼，將模型搬移至 GPU (CUDA) 加速...")
                _jina_clip_model.to("cuda")
            except Exception as te:
                logger.warning(f"將 Jina CLIP 搬移至 GPU 失敗，將在 CPU 上推論: {te}")
                use_cuda = False

        try:
            for chunk_dict in chunks:
                try:
                    text_content = chunk_dict.get("text", "")
                    image_base64 = chunk_dict.get("image_base64")

                    if image_base64:
                        image_data = base64.b64decode(image_base64)
                        image = PILImage.open(io.BytesIO(image_data)).convert("RGB")
                        with torch.no_grad():
                            # Jina CLIP accepts a list of PIL Images directly
                            emb = _jina_clip_model.encode_image([image])
                            if hasattr(emb, "cpu"):
                                emb = emb.cpu().numpy()
                            if emb.ndim == 2:
                                emb = emb[0]
                    else:
                        with torch.no_grad():
                            emb = _jina_clip_model.encode_text([text_content])
                            if hasattr(emb, "cpu"):
                                emb = emb.cpu().numpy()
                            if emb.ndim == 2:
                                emb = emb[0]

                    embeddings.append(emb.astype(np.float32))
                    total_tokens += len(text_content) // 2
                except Exception as e:
                    logger.error(f"Jina CLIP 嵌入生成失敗：{e}")
                    dim = 1024 if "v2" in model.lower() else 768
                    embeddings.append(np.zeros(dim, dtype=np.float32))
        finally:
            # 確保在編碼結束後，將模型移回 CPU 並清理快取
            if use_cuda:
                try:
                    logger.info("Jina CLIP 編碼完成，將模型移回 CPU 並清理 CUDA 快取...")
                    _jina_clip_model.to("cpu")
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception as te:
                    logger.warning(f"移回 Jina CLIP 至 CPU 失敗: {te}")

    else:
        # Fallback to Ollama
        client = _get_ollama_client()
        for chunk_dict in chunks:
            try:
                response = client.embeddings.create(
                    model=model, input=chunk_dict.get("text", "")
                )
                embeddings.append(response.data[0].embedding)
                if hasattr(response, 'usage') and response.usage:
                    total_tokens += response.usage.total_tokens
            except Exception as e:
                logger.error(f"Ollama 嵌入生成失敗：{e}")
                embeddings.append([0.0] * 768)

    return np.array(embeddings, dtype=np.float32), total_tokens


# ========== 向量儲存 ==========

def save_vector_store(
    notebook_id: str, chunks: list[dict], embeddings: np.ndarray
) -> None:
    """
    將切片和對應的嵌入向量儲存到磁碟。

    參數:
        notebook_id: 筆記本的唯一識別碼
        chunks: 切片列表（含結構化欄位）
        embeddings: 嵌入向量的 numpy 陣列
    """
    store_dir = os.path.join(VECTOR_STORE_DIR, notebook_id)
    os.makedirs(store_dir, exist_ok=True)

    # 儲存切片為 JSON 檔案
    chunks_path = os.path.join(store_dir, "chunks.json")
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    # 儲存嵌入向量為 NumPy 二進位檔案
    embeddings_path = os.path.join(store_dir, "embeddings.npy")
    np.save(embeddings_path, embeddings)

    logger.info(f"向量儲存完成：{notebook_id}，共 {len(chunks)} 個切片")


def load_vector_store(
    notebook_id: str,
) -> tuple[list[dict], np.ndarray] | None:
    """
    從磁碟載入指定筆記本的切片和嵌入向量。

    參數:
        notebook_id: 筆記本的唯一識別碼

    回傳:
        (切片列表, 嵌入向量陣列) 的元組，若不存在則回傳 None
    """
    store_dir = os.path.join(VECTOR_STORE_DIR, notebook_id)
    chunks_path = os.path.join(store_dir, "chunks.json")
    embeddings_path = os.path.join(store_dir, "embeddings.npy")

    if not os.path.exists(chunks_path) or not os.path.exists(embeddings_path):
        return None

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # 相容舊版純字串切片，在載入時統一轉為 dict 格式
    normalized_chunks = []
    for i, c in enumerate(chunks):
        if isinstance(c, str):
            normalized_chunks.append({
                "text": c,
                "chunk_type": "text",
                "section_hierarchy": [],
                "heading": "",
                "has_image": False,
                "image_base64": None,
                "image_ext": None,
                "char_count": len(c),
            })
        elif isinstance(c, dict):
            # 確保欄位齊全
            c_copy = dict(c)
            if "text" not in c_copy:
                c_copy["text"] = ""
            if "chunk_type" not in c_copy:
                c_copy["chunk_type"] = "text"
            if "section_hierarchy" not in c_copy:
                c_copy["section_hierarchy"] = []
            if "heading" not in c_copy:
                c_copy["heading"] = ""
            if "has_image" not in c_copy:
                has_image = c_copy.get("image_base64") and len(c_copy.get("image_base64", "")) > 0
                c_copy["has_image"] = bool(has_image)
            if "image_base64" not in c_copy:
                c_copy["image_base64"] = None
            if "image_ext" not in c_copy:
                c_copy["image_ext"] = "png"
            if "char_count" not in c_copy:
                c_copy["char_count"] = len(c_copy["text"])
            normalized_chunks.append(c_copy)
        else:
            normalized_chunks.append({
                "text": str(c),
                "chunk_type": "text",
                "section_hierarchy": [],
                "heading": "",
                "has_image": False,
                "image_base64": None,
                "image_ext": None,
                "char_count": len(str(c)),
            })
    chunks = normalized_chunks

    embeddings = np.load(embeddings_path)

    return chunks, embeddings


# ========== 向量搜尋 ==========

def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    計算兩個向量之間的餘弦相似度。
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def search_similar(
    query: str,
    notebook_id: str,
    embedding_model: str,
    top_k: int = 5,
    return_scores: bool = False,
    use_reranker: bool = None,
    return_metadata: bool = False,
) -> list[dict] | tuple[list[dict], dict]:
    """
    使用向量相似度搜尋與查詢最相關的切片，並支援第二階段 Reranker 重排。

    參數:
        query: 使用者的查詢文字
        notebook_id: 筆記本的唯一識別碼
        embedding_model: 嵌入模型名稱
        top_k: 回傳最相似的前 K 個切片
        return_scores: 若為 True，每個結果會額外包含 "score" 與 "chunk_index" 欄位
        use_reranker: 是否啟用 Reranker
        return_metadata: 若為 True，回傳格式將變為元組 (results, metadata)

    回傳:
        最相似的切片列表，或 (切片列表, 檢索元資料) 的元組
    """
    global _qwen_reranker_failed
    store = load_vector_store(notebook_id)
    if store is None:
        logger.warning(f"找不到筆記本 {notebook_id} 的向量儲存")
        return ([], {}) if return_metadata else []

    chunks, embeddings = store

    if len(chunks) == 0:
        return ([], {}) if return_metadata else []
    if embeddings.size == 0:
        raise ValueError("此筆記本的向量庫為空（未生成任何向量）。這通常是因為筆記本建立時所選的嵌入模型在本地載入失敗。請重建筆記本並選用 Gemini Embedding 2 雲端模型。")

    # 初始化檢索狀態元資料
    metadata = {
        "is_reranker_active": False,
        "recall_k": 0,
        "raw_count": len(chunks),
        "after_rerank_count": 0,
        "final_count": 0,
        "filtered_by_cliff": False,
        "scores": []
    }

    # 1. 決定第一階段向量召回的數量 recall_k
    import torch
    cuda_disabled = os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
    gpu_available = torch.cuda.is_available() and not cuda_disabled
    active_reranker_setting = use_reranker if use_reranker is not None else USE_RERANKER
    is_reranker_active = active_reranker_setting and gpu_available and not _qwen_reranker_failed

    if is_reranker_active:
        recall_k = min(len(chunks), max(20, int(top_k * 2.5)))
        if notebook_id:
            notebook_logger.log_event(
                notebook_id, "INFO",
                f"【雙階段檢索】啟用 Reranker 重排。第一階段將召回 {recall_k} 個候選切片，隨後進行第二階段 BGE-Reranker 重排與動態過濾..."
            )
    else:
        recall_k = min(len(chunks), top_k)
        reason = "手動停用" if not active_reranker_setting else ("無 GPU 加速" if not gpu_available else "Reranker 模型載入失敗已降級")
        if notebook_id:
            notebook_logger.log_event(
                notebook_id, "INFO",
                f"【單階段檢索】使用純向量檢索（未啟用 Reranker，原因：{reason}）。將直接檢索最相似的前 {top_k} 個切片。"
            )

    # 2. 向量檢索（第一階段召回）
    query_embedding, _ = generate_embeddings([{"text": query}], embedding_model, notebook_id=notebook_id)
    if query_embedding.size == 0:
        raise ValueError(f"為查詢文字生成嵌入向量失敗。這通常是因為您選用的嵌入模型（{embedding_model}）在本地載入失敗，或 Transformers 套件不支援此模型架換。")

    query_vec = query_embedding[0]

    similarities = []
    for i, emb in enumerate(embeddings):
        sim = _cosine_similarity(query_vec, emb)
        similarities.append((i, sim))

    # 按相似度降序排列，取前 recall_k 個
    similarities.sort(key=lambda x: x[1], reverse=True)
    recall_results = similarities[:recall_k]

    # 3. 進行第二階段 Reranking（若啟用且召回結果不為空）
    top_results = []
    if is_reranker_active and len(recall_results) > 0:
        logger.info(f"Reranker 啟用：第一階段召回了 {len(recall_results)} 個切片，開始使用 BGE-Reranker 進行重排...")
        
        global _qwen_reranker_model
        if _qwen_reranker_model is None and not _qwen_reranker_failed:
            from sentence_transformers import CrossEncoder
            try:
                _qwen_reranker_model = CrossEncoder(
                    RERANKER_MODEL_PATH,
                    trust_remote_code=True,
                    device="cpu"
                )
                logger.info("BGE Reranker 模型載入完成！")
            except Exception as e:
                logger.error(f"BGE Reranker 模型載入失敗：{e}。已標記為失效，避免後續重複嘗試。")
                _qwen_reranker_failed = True
                is_reranker_active = False

        if is_reranker_active and _qwen_reranker_model is not None:
            use_cuda = torch.cuda.is_available() and not cuda_disabled
            if use_cuda:
                try:
                    _qwen_reranker_model.model.to("cuda")
                except Exception as te:
                    logger.warning(f"將 Reranker 搬移至 GPU 失敗: {te}")
                    use_cuda = False
            
            try:
                # 準備 pairs：[query, chunk_text]
                pairs = [[query, chunks[idx]["text"]] for idx, _ in recall_results]
                with torch.no_grad():
                    # 傳入 activation_fn=lambda x: x 獲取原始 logit 得分，避免 Sigmoid 壓縮至極小值
                    rerank_scores = _qwen_reranker_model.predict(pairs, activation_fn=lambda x: x)
                
                # 重新對 recall_results 進行打分與排序
                reranked_results = []
                for idx_in_recall, score in enumerate(rerank_scores):
                    chunk_idx = recall_results[idx_in_recall][0]
                    reranked_results.append((chunk_idx, float(score)))
                
                # 降序排序
                reranked_results.sort(key=lambda x: x[1], reverse=True)
                
                # 1. 進行 Min-Max 歸一化，將原始 Logits 映射到 [0.0, 1.0] 的一致區間
                normalized_results = []
                if reranked_results:
                    raw_scores = [r[1] for r in reranked_results]
                    min_score = min(raw_scores)
                    max_score = max(raw_scores)
                    score_range = max_score - min_score
                    
                    for chunk_idx, raw_score in reranked_results:
                        if score_range > 1e-5:
                            norm_score = (raw_score - min_score) / score_range
                        else:
                            norm_score = 1.0  # 若分數完全一致，全設為 1.0
                        normalized_results.append((chunk_idx, norm_score, raw_score))
                else:
                    normalized_results = []

                # 2. 實施動態過濾與截斷（基於歸一化分數）
                filtered_results = []
                threshold = 0.30  # 歸一化分數最低閾值，低於此門檻直接濾除
                
                # 先進行硬性過濾
                valid_results = [r for r in normalized_results if r[1] >= threshold]
                
                # 再進行斷崖式截斷檢測
                if valid_results:
                    filtered_results.append(valid_results[0])
                    for i in range(1, len(valid_results)):
                        prev_score = valid_results[i-1][1]
                        curr_score = valid_results[i][1]
                        # 當分數出現顯著斷崖（差值 > 0.35）且當前分數已低於中等關聯（< 0.50）時截斷
                        if (prev_score - curr_score) > 0.35 and curr_score < 0.50:
                            logger.info(f"檢測到重排分數斷崖式下跌 (從 {prev_score:.2f} 降至 {curr_score:.2f})，將在位置 {i} 進行動態截斷。")
                            metadata["filtered_by_cliff"] = True
                            if notebook_id:
                                notebook_logger.log_event(
                                    notebook_id, "INFO",
                                    f"檢測到檢索內容關聯度斷崖式下跌（重排得分從 {prev_score:.2f} 驟降至 {curr_score:.2f}），已自動過濾後續無關切片。"
                                )
                            break
                        filtered_results.append(valid_results[i])
                else:
                    # 保底留一個最相關的，避免 LLM 完全沒有上下文
                    if normalized_results:
                        filtered_results = normalized_results[:1]
                    logger.info("重排分數全部低於閾值，保底保留 Top 1 切片。")
                
                # 3. 自適應動態數量控制（擴展與收縮）
                # 計算高關聯度（分數 >= 0.60）的切片數量
                high_corr_count = sum(1 for r in filtered_results if r[1] >= 0.60)
                # 若高關聯切片多，允許動態擴展至最多 12 個；若少，則保底 top_k 數量（若 filtered_results 有足夠切片）
                actual_limit = max(top_k, min(high_corr_count, 12))
                top_results = [(r[0], r[1]) for r in filtered_results[:actual_limit]]
                
                # 記錄元資料
                metadata["is_reranker_active"] = True
                metadata["recall_k"] = recall_k
                metadata["after_rerank_count"] = len(reranked_results)
                metadata["final_count"] = len(top_results)
                metadata["scores"] = [round(r[1], 4) for r in top_results]
                
                # 記錄最終採用的切片與得分資訊到 notebook_log
                scores_str = ", ".join([f"#{r[0]}(得分:{r[1]:.2f})" for r in top_results])
                if notebook_id:
                    notebook_logger.log_event(
                        notebook_id, "INFO",
                        f"Reranker 重排與自適應過濾完成。原始召回 {recall_k} 個 -> 動態過濾後保留 {len(top_results)} 個切片，評估得分：[{scores_str}]"
                    )
                
            except Exception as e:
                logger.error(f"Rerank 過程失敗，退回到向量召回結果：{e}")
                top_results = recall_results[:top_k]
                metadata["is_reranker_active"] = False
                metadata["recall_k"] = len(recall_results)
                metadata["after_rerank_count"] = len(recall_results)
                metadata["final_count"] = len(top_results)
                metadata["scores"] = [round(r[1], 4) for r in top_results]
            finally:
                if use_cuda:
                    try:
                        _qwen_reranker_model.model.to("cpu")
                        import gc
                        gc.collect()
                        torch.cuda.empty_cache()
                    except Exception as te:
                        logger.warning(f"將 Reranker 移回 CPU 失敗: {te}")
        else:
            top_results = recall_results[:top_k]
            metadata["is_reranker_active"] = False
            metadata["recall_k"] = len(recall_results)
            metadata["after_rerank_count"] = len(recall_results)
            metadata["final_count"] = len(top_results)
            metadata["scores"] = [round(r[1], 4) for r in top_results]
    else:
        top_results = recall_results[:top_k]
        metadata["is_reranker_active"] = False
        metadata["recall_k"] = len(recall_results)
        metadata["after_rerank_count"] = len(recall_results)
        metadata["final_count"] = len(top_results)
        metadata["scores"] = [round(r[1], 4) for r in top_results]
        
        # 對純向量相似度做排序與紀錄 log
        scores_str = ", ".join([f"#{r[0]}(相似度:{r[1]:.3f})" for r in top_results])
        if notebook_id:
            notebook_logger.log_event(
                notebook_id, "INFO",
                f"純向量檢索完成。最終保留前 {len(top_results)} 個切片，相似度得分：[{scores_str}]"
            )

    if return_scores:
        results = []
        for idx, score in top_results:
            chunk = dict(chunks[idx])
            chunk["score"] = round(score, 4)
            chunk["chunk_index"] = idx
            results.append(chunk)
    else:
        results = [chunks[idx] for idx, _ in top_results]

    if return_metadata:
        return results, metadata
    else:
        return results



def extract_full_text(file_paths: list[str], notebook_id: str = None) -> str:
    """
    從多個檔案中擷取完整的原始純文字內容（完全不分塊、無重疊）。
    PDF 使用 Marker 解析，非 PDF 使用純文字讀取。
    """
    full_text_parts = []
    for file_path in file_paths:
        if file_path.lower().endswith(".pdf"):
            parsed = parse_pdf_with_marker(file_path, notebook_id=notebook_id)
            if parsed["markdown"]:
                full_text_parts.append(parsed["markdown"])
        else:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    full_text_parts.append(f.read())
            except Exception as e:
                logger.warning(f"無法讀取檔案 {file_path}：{e}")
    return "\n\n---\n\n".join(full_text_parts)


# ========== 完整處理管線 ==========

def process_uploaded_files(
    notebook_id: str, file_paths: list[str], embedding_model: str
) -> None:
    """
    完整的檔案處理管線：PDF 解析 → 結構感知切片 → 生成嵌入向量 → 儲存。
    並將最終狀態更新至資料庫。

    參數:
        notebook_id: 筆記本的唯一識別碼
        file_paths: 上傳檔案的路徑列表
        embedding_model: 使用的嵌入模型名稱
    """
    from database import update_notebook_vector_status, increment_model_stats

    logger.info(f"開始處理筆記本 {notebook_id} 的上傳檔案，共 {len(file_paths)} 個檔案")
    notebook_logger.log_event(notebook_id, "INFO", f"開始處理向量化，使用模型: {embedding_model}")

    try:
        # 步驟 1-2：解析並切片所有檔案
        all_chunks = []
        full_text_parts = []
        for file_path in file_paths:
            if file_path.lower().endswith(".pdf"):
                notebook_logger.log_event(notebook_id, "INFO", f"正在使用 Marker 解析: {os.path.basename(file_path)}")
                parsed = parse_pdf_with_marker(file_path, notebook_id=notebook_id)

                if parsed["markdown"]:
                    full_text_parts.append(parsed["markdown"])
                    pdf_chunks = structure_aware_chunk(
                        parsed["markdown"], parsed["images"]
                    )
                    all_chunks.extend(pdf_chunks)
                    notebook_logger.log_event(
                        notebook_id, "INFO",
                        f"Marker 解析完成，產生 {len(pdf_chunks)} 個結構化切片"
                    )
                else:
                    notebook_logger.log_event(notebook_id, "ERROR", f"Marker 無法解析: {os.path.basename(file_path)}")
            else:
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        text = f.read()
                        full_text_parts.append(text)
                        txt_chunks = chunk_text(text)
                        all_chunks.extend(txt_chunks)
                except Exception as e:
                    logger.warning(f"無法讀取檔案 {file_path}：{e}")

        if not all_chunks:
            logger.warning(f"筆記本 {notebook_id} 未擷取到任何內容")
            notebook_logger.log_event(notebook_id, "ERROR", "未擷取到任何內容，處理失敗")
            update_notebook_vector_status(notebook_id, "failed")
            return

        # 記錄切片統計
        type_counts = {}
        for c in all_chunks:
            t = c.get("chunk_type", "text")
            type_counts[t] = type_counts.get(t, 0) + 1
        stats_msg = "、".join(f"{t}={n}" for t, n in type_counts.items())
        logger.info(f"結構感知切片完成，共 {len(all_chunks)} 個塊（{stats_msg}）")

        # 步驟 3：生成嵌入向量
        notebook_logger.log_event(notebook_id, "INFO", f"開始生成嵌入向量，共 {len(all_chunks)} 個切片")
        embeddings, tokens_used = generate_embeddings(all_chunks, embedding_model, notebook_id=notebook_id)
        logger.info(f"嵌入向量生成完成，形狀：{embeddings.shape}，Token消耗：{tokens_used}")

        # 步驟 4：儲存向量資料
        save_vector_store(notebook_id, all_chunks, embeddings)

        # 儲存原始全文到 raw_text.txt (重用已解析文本，避免二次解析)
        try:
            raw_text = "\n\n---\n\n".join(full_text_parts)
            store_dir = os.path.join(VECTOR_STORE_DIR, notebook_id)
            os.makedirs(store_dir, exist_ok=True)
            with open(os.path.join(store_dir, "raw_text.txt"), "w", encoding="utf-8") as f:
                f.write(raw_text)
            logger.info(f"原始全文已儲存：{notebook_id}，共 {len(raw_text)} 字元")
        except Exception as e:
            logger.error(f"儲存原始全文失敗：{e}")

        # 更新模型使用統計與狀態
        increment_model_stats(notebook_id, embedding_model, "embedding", tokens=tokens_used)
        update_notebook_vector_status(notebook_id, "completed")

        logger.info(f"筆記本 {notebook_id} 的檔案處理完成")
        notebook_logger.log_event(
            notebook_id, "SUCCESS",
            f"向量化完成，共 {len(all_chunks)} 個結構化切片（{stats_msg}），消耗 {tokens_used} Tokens"
        )
    except Exception as e:
        logger.error(f"筆記本 {notebook_id} 的檔案處理失敗：{e}")
        notebook_logger.log_event(notebook_id, "ERROR", f"向量化失敗: {e}")
        update_notebook_vector_status(notebook_id, "failed")
    finally:
        # 釋放 Marker PDF 轉換器模型的顯存佔用以釋放顯存
        global _marker_converter
        if _marker_converter is not None:
            logger.info("正在釋放 Marker PDF 轉換器以釋出顯存...")
            try:
                for k, v in list(_marker_converter.artifact_dict.items()):
                    if k == "llm_service":
                        continue
                    if hasattr(v, "model"):
                        try:
                            v.model.to("cpu")
                        except Exception:
                            pass
                    elif hasattr(v, "foundation_predictor") and hasattr(v.foundation_predictor, "model"):
                        try:
                            v.foundation_predictor.model.to("cpu")
                        except Exception:
                            pass
                del _marker_converter
                _marker_converter = None
            except Exception as ce:
                logger.warning(f"釋放 Marker 顯存失敗: {ce}")
            
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
            logger.info("Marker 顯存釋放與 PyTorch 緩存清理完成。")


def delete_vector_store(notebook_id: str) -> None:
    """
    刪除指定筆記本的向量儲存目錄。

    參數:
        notebook_id: 筆記本的唯一識別碼
    """
    store_dir = os.path.join(VECTOR_STORE_DIR, notebook_id)
    if os.path.exists(store_dir):
        shutil.rmtree(store_dir)
        logger.info(f"已刪除筆記本 {notebook_id} 的向量儲存")
