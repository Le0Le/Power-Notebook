"""
LLM 服務模組 - 負責語言模型的串流呼叫，包含摘要生成與 RAG 增強聊天。

支援的語言模型：
- gemini-3.5-flash：透過 Google Gemini API 呼叫
- qwen3.6：透過本地端 Ollama 服務呼叫

所有串流函式皆為非同步生成器，逐個 token 回傳文字內容。
"""

import os
import logging
import notebook_logger
from typing import AsyncGenerator

logger = logging.getLogger(__name__)

# ========== 延遲初始化的模型客戶端（模組級別單例） ==========

_gemini_client = None
_ollama_client = None
_mistral_client = None

def _get_gemini_client():
    """
    延遲初始化並取得 Google Gemini API 客戶端（單例模式）。
    API 金鑰從環境變數 GEMINI_API_KEY 讀取。
    """
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("未設定 GEMINI_API_KEY 環境變數")
        _gemini_client = genai.Client(api_key=api_key)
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


def _get_mistral_client():
    """
    延遲初始化並取得 Mistral AI OpenAI 相容 API 客戶端（單例模式）。
    讀取 MISTRAL_API_KEY 或是 ministral 環境變數。
    """
    global _mistral_client
    if _mistral_client is None:
        import openai
        api_key = os.environ.get("MISTRAL_API_KEY") or os.environ.get("ministral") or os.environ.get("mistral")
        if not api_key:
            raise ValueError("未設定 MISTRAL_API_KEY、ministral 或 mistral 環境變數")
        _mistral_client = openai.OpenAI(
            base_url="https://api.mistral.ai/v1", api_key=api_key
        )
    return _mistral_client


async def _stream_mistral(
    messages: list[dict], model: str, usage_tracker: dict = None
) -> AsyncGenerator[str, None]:
    """
    透過 Mistral AI API 進行串流生成（使用 OpenAI 相容客戶端）。
    """
    import asyncio

    client = _get_mistral_client()

    def _sync_stream():
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
        )
        for chunk in response:
            if usage_tracker is not None and hasattr(chunk, 'usage') and chunk.usage:
                usage_tracker["tokens"] = getattr(chunk.usage, 'total_tokens', 0)
            if chunk.choices and len(chunk.choices) > 0 and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    loop = asyncio.get_event_loop()
    sync_gen = _sync_stream()

    def _safe_next():
        try:
            return next(sync_gen)
        except StopIteration:
            return None

    while True:
        token = await loop.run_in_executor(None, _safe_next)
        if token is None:
            break
        yield token



# ========== 系統提示詞 ==========

SUMMARY_PROMPT = (
    "請根據下方的論文內容，撰寫一份結構嚴謹、重點明確的摘要。"
)

RAG_SYSTEM_PROMPT = """你是一位專業的學術研究助理。請根據以下提供的論文相關段落來回答用戶的問題。

【回答指南】
1. 僅根據「相關論文段落」中提供的真實內容進行回答，不要幻想或編造事实。
2. 提供的段落中可能包含部分與問題無關的雜訊或無關背景。請你對每一段落進行嚴格的相關性評估，必須「主動且完全忽略無關段落」，絕對不可將無關的段落內容摻雜或硬湊到答案中。
3. 如果所有提供的段落中都沒有與問題相關的資訊，或者資訊不足以完整回答，請「務必在答案開頭誠實且明確地告知」：「在提供的論文段落中，資訊不足以完整回答此問題（或沒有找到相關資訊）」，隨後才能嘗試以你本身的學術背景知識進行補充說明（並請清楚註明「以下為學術知識補充」）。
4. 當提及論文中特定的章節或觀點時，請務必結合段落中標註的來源標記進行標註（例如使用 `[來源：章節名稱 (Chunk #N)]`，N 為該分塊的編號），這對於系統提供文獻點擊跳轉至關重要。
5. 請務必全程使用「繁體中文」回答。

--- 相關論文段落 ---
{context}
--- 段落結束 ---"""



async def _stream_gemini(contents: list | str, model: str, usage_tracker: dict = None) -> AsyncGenerator[str, None]:
    """
    透過 Google Gemini API 進行串流生成。

    參數:
        contents: 組合好的提示詞或多模態物件列表 (list | str)
        model: Gemini 模型名稱
        usage_tracker: 用於記錄 Token 使用量的可變字典
    """
    import asyncio

    client = _get_gemini_client()

    def _sync_stream():
        """同步串流生成器（在執行緒池中執行）"""
        response = client.models.generate_content_stream(
            model=model,
            contents=contents,
        )
        for chunk in response:
            if usage_tracker is not None and hasattr(chunk, 'usage_metadata') and chunk.usage_metadata:
                usage_tracker["tokens"] = getattr(chunk.usage_metadata, 'total_token_count', 0)
            if chunk.text:
                yield chunk.text

    # 將同步串流包裝為非同步生成器
    loop = asyncio.get_event_loop()
    sync_gen = _sync_stream()

    def _safe_next():
        try:
            return next(sync_gen)
        except StopIteration:
            return None

    while True:
        token = await loop.run_in_executor(None, _safe_next)
        if token is None:
            break
        yield token


async def _stream_ollama(
    messages: list[dict], model: str, usage_tracker: dict = None
) -> AsyncGenerator[str, None]:
    """
    透過 Ollama OpenAI 相容 API 進行串流生成。

    參數:
        messages: OpenAI 格式的訊息列表
        model: Ollama 模型名稱
        usage_tracker: 用於記錄 Token 使用量的可變字典
    """
    import asyncio

    client = _get_ollama_client()

    def _sync_stream():
        """同步串流生成器（在執行緒池中執行）"""
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True} if usage_tracker is not None else None
        )
        for chunk in response:
            if usage_tracker is not None and hasattr(chunk, 'usage') and chunk.usage:
                usage_tracker["tokens"] = getattr(chunk.usage, 'total_tokens', 0)
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    # 將同步串流包裝為非同步生成器
    loop = asyncio.get_event_loop()
    sync_gen = _sync_stream()

    def _safe_next():
        try:
            return next(sync_gen)
        except StopIteration:
            return None

    while True:
        token = await loop.run_in_executor(None, _safe_next)
        if token is None:
            break
        yield token


async def _unload_ollama_model(model_name: str):
    """向本地 Ollama 發送卸載模型請求，以釋放顯存"""
    if "gemini" in model_name.lower():
        return
    try:
        import urllib.request
        import json
        import asyncio
        from ollama_helper import get_ollama_base_url
        base_url = get_ollama_base_url()
        req = urllib.request.Request(
            f"{base_url}/api/generate",
            data=json.dumps({"model": model_name, "prompt": "", "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        loop = asyncio.get_event_loop()
        def _unload():
            try:
                with urllib.request.urlopen(req, timeout=1.0) as r:
                    pass
            except Exception:
                pass
        await loop.run_in_executor(None, _unload)
        logger.info(f"已成功要求 Ollama 卸載模型 {model_name} 以釋放顯存。")
    except Exception as e:
        logger.warning(f"發送 Ollama 卸載模型請求失敗: {e}")


async def stream_summary(
    notebook_id: str, llm_model: str, embedding_model: str
) -> AsyncGenerator[str, None]:
    """
    為指定筆記本生成學術摘要的串流回應。

    流程：
    1. 載入筆記本的所有文字塊
    2. 合併文字（超過 30000 字元則截斷）
    3. 組合摘要提示詞與文字內容
    4. 呼叫 LLM 串流生成並逐 token 回傳
    5. 完成後儲存摘要至資料庫
    6. 更新模型使用統計

    參數:
        notebook_id: 筆記本的唯一識別碼
        llm_model: 使用的語言模型名稱
        embedding_model: 嵌入模型名稱（用於統計記錄）

    產出:
        逐個 token 的文字內容
    """
    from rag_service import load_vector_store
    from database import update_notebook_summary, increment_model_stats

    try:
        # 步驟 1：載入所有文字塊
        store = load_vector_store(notebook_id)
        if store is None:
            yield "錯誤：找不到此筆記本的文字資料。請確認檔案已上傳且處理完成。"
            return

        chunks, _ = store

        if not chunks:
            yield "錯誤：此筆記本沒有可用的文字內容。"
            return

        # 步驟 2：合併文字，以標題路徑作為分隔標記，保留文件結構
        text_parts = []
        for c in chunks:
            heading = c.get("heading", "")
            hierarchy = c.get("section_hierarchy", [])
            text = c.get("text", "")
            if hierarchy:
                section_path = " > ".join(hierarchy)
                text_parts.append(f"[{section_path}]\n{text}")
            elif heading:
                text_parts.append(f"[{heading}]\n{text}")
            else:
                text_parts.append(text)
        full_text = "\n\n".join(text_parts)
        # Gemini 與 Mistral 支援超長上下文，本地模型則限制在 15000 字元以防止超出窗口忘記 Prompt
        if "gemini" in llm_model.lower() or "mistral" in llm_model.lower() or "pixtral" in llm_model.lower():
            max_chars = 200000
        else:
            max_chars = 15000
        if len(full_text) > max_chars:
            full_text = full_text[:max_chars]
            logger.info(f"文字內容超過 {max_chars} 字元，已截斷")

        # 步驟 3：組合完整提示詞
        prompt = f"{SUMMARY_PROMPT}\n\n--- 論文內容 ---\n{full_text}\n--- 內容結束 ---"

        notebook_logger.log_event(
            notebook_id,
            "INFO",
            f"開始生成摘要。呼叫 API: POST /api/notebooks/{notebook_id}/summary | 呼叫 LLM 模型: {llm_model}",
        )
        
        # 步驟 4：呼叫 LLM 串流生成
        full_response = ""
        usage_tracker = {"tokens": 0}

        if "gemini" in llm_model.lower():
            async for token in _stream_gemini(prompt, model=llm_model, usage_tracker=usage_tracker):
                full_response += token
                yield token

        elif "mistral" in llm_model.lower() or "pixtral" in llm_model.lower():
            messages = [
                {"role": "system", "content": SUMMARY_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"--- 論文內容 ---\n"
                        f"{full_text}\n"
                        f"--- 論文內容結束 ---\n\n"
                        f"【請務必全程使用「繁體中文」撰寫學術摘要！】\n"
                        f"請根據上方提供的論文內容，直接且嚴格依照以下格式生成濃縮精華摘要。不要包含任何前言或後記：\n\n"
                        f"格式要求：\n"
                        f"## 1. 研究背景與動機\n"
                        f"（在此條列式或段落式列出研究領域的核心挑戰或瓶頸、現有不足、研究出發點）\n\n"
                        f"## 2. 核心方法與技術創新\n"
                        f"（在此列出新方法、架構、創新點與 LaTeX 公式）\n\n"
                        f"## 3. 實驗設計與關鍵結果\n"
                        f"（在此列出資料集、指標、最關鍵對比數據）\n\n"
                        f"## 4. 研究結論與展望\n"
                        f"（在此列出核心貢獻、侷限與未來方向）\n"
                    )
                },
            ]
            async for token in _stream_mistral(messages, model=llm_model, usage_tracker=usage_tracker):
                full_response += token
                yield token

        else:
            messages = [
                {"role": "system", "content": SUMMARY_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"--- 論文內容 ---\n"
                        f"{full_text}\n"
                        f"--- 論文內容結束 ---\n\n"
                        f"【請務必全程使用「繁體中文」撰寫學術摘要！】\n"
                        f"請根據上方提供的論文內容，直接且嚴格依照以下格式生成濃縮精華摘要。絕對禁止輸出任何 <think> 標籤和思考過程，直接輸出摘要主體，不要包含前言或後記：\n\n"
                        f"格式要求：\n"
                        f"## 1. 研究背景與動機\n"
                        f"（在此條列式或段落式列出研究領域的核心挑戰或瓶頸、現有不足、研究出發點）\n\n"
                        f"## 2. 核心方法與技術創新\n"
                        f"（在此列出新方法、架構、創新點與 LaTeX 公式）\n\n"
                        f"## 3. 實驗設計與關鍵結果\n"
                        f"（在此列出資料集、指標、最關鍵對比數據）\n\n"
                        f"## 4. 研究結論與展望\n"
                        f"（在此列出核心貢獻、侷限與未來方向）\n"
                    )
                },
            ]
            # 過濾 Qwen3 思考標籤
            in_think_block = False
            async for token in _stream_ollama(messages, model=llm_model, usage_tracker=usage_tracker):
                # 偵測並過濾 <think>...</think> 區塊
                if "<think>" in token:
                    in_think_block = True
                    token = token.split("<think>")[0]
                    if token:
                        full_response += token
                        yield token
                    continue
                if "</think>" in token:
                    in_think_block = False
                    token = token.split("</think>")[-1]
                    if token:
                        full_response += token
                        yield token
                    continue
                if in_think_block:
                    continue
                full_response += token
                yield token

        # 步驟 5：更新模型使用統計（摘要保存由 main.py 的 on_complete 回呼負責）
        increment_model_stats(notebook_id, llm_model, "llm", tokens=usage_tracker["tokens"])
        
        notebook_logger.log_event(
            notebook_id,
            "SUCCESS",
            f"摘要生成完成。呼叫 LLM 模型: {llm_model} | 消耗 {usage_tracker['tokens']} Tokens",
        )
    finally:
        await _unload_ollama_model(llm_model)


async def stream_chat(
    notebook_id: str,
    query: str,
    llm_model: str,
    embedding_model: str,
    chat_history: list[dict],
    use_reranker: bool = True,
) -> AsyncGenerator[str, None]:
    """
    基於 RAG 的聊天串流回應。

    流程：
    1. 使用向量搜尋找出與查詢最相關的文字塊（前 5 名）
    2. 建構含上下文的系統提示詞
    3. 加入最近的聊天記錄（最多 10 則）
    4. 呼叫 LLM 串流生成並逐 token 回傳
    5. 完成後儲存使用者訊息與助手回應至聊天記錄
    6. 更新模型使用統計

    參數:
        notebook_id: 筆記本的唯一識別碼
        query: 使用者的問題
        llm_model: 使用的語言模型名稱
        embedding_model: 嵌入模型名稱
        chat_history: 現有的聊天記錄列表

    產出:
        逐個 token 的文字內容
    """
    from rag_service import search_similar
    from database import add_chat, increment_model_stats

    # 判斷 embedding 與 LLM 的 Log 描述
    emb_desc = "正在呼叫embedding 模型 api" if "gemini" in embedding_model.lower() else f"正在載入embedding 模型 {embedding_model}"
    llm_desc = "正在呼叫 LLM API" if ("gemini" in llm_model.lower() or "mistral" in llm_model.lower() or "pixtral" in llm_model.lower()) else "正在載入本地端 LLM 模型"

    # 記錄開始問答日誌
    notebook_logger.log_event(
        notebook_id,
        "CHAT",
        f"使用者提問。呼叫 API: POST /api/notebooks/{notebook_id}/chat | 呼叫 LLM 模型: {llm_model} | 呼叫 Embedding 模型: {embedding_model} | 提問內容: {query}",
    )
    notebook_logger.log_event(notebook_id, "INFO", f"使用者提問:{query}，{emb_desc}...")

    try:
        # 步驟 1：RAG 搜尋相關切片（含結構化元資料、chunk_index 與檢索元資料）
        try:
            relevant_chunks, search_meta = search_similar(
                query, notebook_id, embedding_model, top_k=8, return_scores=True, use_reranker=use_reranker, return_metadata=True
            )
            chunk_indices = [c["chunk_index"] for c in relevant_chunks] if relevant_chunks else []
        except Exception as e:
            err_msg = f"使用者提問:{query}，{emb_desc}，相似度比對失敗：{e}"
            notebook_logger.log_event(notebook_id, "ERROR", err_msg)
            raise e

        # 記錄詳細的檢索與過濾資訊
        is_rerank_used = search_meta.get("is_reranker_active", False)
        rerank_desc = "向量相似度 + BGE-Reranker 重排" if is_rerank_used else "純向量檢索"
        filter_desc = f"[原始召回 {search_meta.get('recall_k', 0)} 個 -> 動態自適應篩選後保留 {search_meta.get('final_count', 0)} 個]"
        scores_detail = ", ".join([f"#{c['chunk_index']}(得分:{c['score']})" for c in relevant_chunks])
        cliff_flag = " (檢測到得分斷崖跌落並自動截斷)" if search_meta.get("filtered_by_cliff", False) else ""

        log_detail_msg = (
            f"檢索模式: [{rerank_desc}] | "
            f"動態過濾: {filter_desc}{cliff_flag} | "
            f"最終保留切片編號與得分: [{scores_detail}]，{llm_desc}..."
        )
        notebook_logger.log_event(
            notebook_id,
            "INFO",
            log_detail_msg
        )

        image_parts = []
        
        if relevant_chunks:
            context_parts = []
            for i, c in enumerate(relevant_chunks):
                hierarchy = c.get("section_hierarchy", [])
                text = c.get("text", "")
                # 在每個 chunk 前附加來源章節路徑，幫助 LLM 理解上下文
                chunk_idx = c.get("chunk_index", i)
                header = ""
                if hierarchy:
                    header = f"[來源：{' > '.join(hierarchy)} (Chunk #{chunk_idx + 1})]\\n"
                else:
                    header = f"[來源：未知章節 (Chunk #{chunk_idx + 1})]\\n"
                context_parts.append(f"{header}{text}")
                
                # 如果是 Gemini 模型，且切片內含圖片，我們將其提取為 Part 傳給 Gemini，讓模型能「真正看見」圖片！
                if "gemini" in llm_model.lower() and c.get("has_image") and c.get("image_base64"):
                    try:
                        import base64
                        from google.genai import types
                        img_data = base64.b64decode(c["image_base64"])
                        mime_type = f"image/{c.get('image_ext', 'png')}"
                        image_parts.append(types.Part.from_bytes(data=img_data, mime_type=mime_type))
                    except Exception as e:
                        logger.warning(f"RAG 擷取圖片 Part 失敗: {e}")
                        
            context = "\n\n---\n\n".join(context_parts)
        else:
            context = "（未找到相關段落）"

        # 步驟 2：建構系統提示詞
        system_prompt = RAG_SYSTEM_PROMPT.format(context=context)

        # 步驟 3：組合訊息（包含最近 10 則聊天記錄）
        recent_history = chat_history[-10:] if len(chat_history) > 10 else chat_history

        # 步驟 4：呼叫 LLM 串流生成
        full_response = ""
        usage_tracker = {"tokens": 0}

        if "gemini" in llm_model.lower():
            # 為 Gemini 建構多模態 Prompt 列表（包含 System Prompt、歷史對話、圖片 Part、使用者問題）
            # Gemini 支援 types.Part 與 String 混合的 contents 列表
            conversation_contents = []
            
            # 1. 系統提示詞（包含 context 與來源路徑說明）
            conversation_contents.append(system_prompt + "\n\n")
            
            # 2. 歷史對話
            for msg in recent_history:
                role_label = "使用者" if msg["role"] == "user" else "助手"
                conversation_contents.append(f"{role_label}：{msg['content']}\n\n")
                
            # 3. 當前使用者問題（加入繁體中文強制要求）
            user_query_content = f"使用者：{query}\n\n(請務必使用繁體中文回答)\n\n助手："
            conversation_contents.append(user_query_content)
            
            # 4. 併入 RAG 检索到的圖片 (若有的話)
            if image_parts:
                conversation_contents.extend(image_parts)
                
            async for token in _stream_gemini(conversation_contents, model=llm_model, usage_tracker=usage_tracker):
                full_response += token
                yield token

        elif "mistral" in llm_model.lower() or "pixtral" in llm_model.lower():
            # 為 Mistral/Pixtral 建構相容於 OpenAI 的訊息格式
            messages = [{"role": "system", "content": system_prompt}]

            for msg in recent_history:
                messages.append({"role": msg["role"], "content": msg["content"]})

            # 置底提醒與繁體中文要求
            chat_query = query
            if not chat_query.strip().endswith("請用繁體中文回答") and not chat_query.strip().endswith("請用中文回答"):
                chat_query += "\n\n(請務必全程使用繁體中文回答，且直接輸出答案，不要輸出任何思考過程。)"
            else:
                chat_query += "\n\n(請直接輸出繁體中文答案，不要輸出任何思考過程。)"

            # 對於 Pixtral 模型，支援多模態圖片發送
            has_images = False
            image_urls = []
            if "pixtral" in llm_model.lower():
                for c in relevant_chunks:
                    if c.get("has_image") and c.get("image_base64"):
                        has_images = True
                        mime_type = f"image/{c.get('image_ext', 'png')}"
                        if mime_type == "image/jpg":
                            mime_type = "image/jpeg"
                        image_urls.append(f"data:{mime_type};base64,{c['image_base64']}")

            if has_images:
                content_list = [{"type": "text", "text": chat_query}]
                for img_url in image_urls:
                    content_list.append({
                        "type": "image_url",
                        "image_url": {"url": img_url}
                    })
                messages.append({"role": "user", "content": content_list})
            else:
                messages.append({"role": "user", "content": chat_query})

            async for token in _stream_mistral(messages, model=llm_model, usage_tracker=usage_tracker):
                full_response += token
                yield token

        else:
            # 為 Ollama 建構 OpenAI 格式的訊息列表
            messages = [{"role": "system", "content": system_prompt}]

            for msg in recent_history:
                messages.append({"role": msg["role"], "content": msg["content"]})

            # 置底提醒：請使用繁體中文回答，並強烈要求不要輸出任何思考過程或 <think> 標籤
            chat_query = query
            if not chat_query.strip().endswith("請用繁體中文回答") and not chat_query.strip().endswith("請用中文回答"):
                chat_query += "\n\n(請務必全程使用繁體中文回答，且直接輸出答案，不要輸出任何思考過程或 <think> 標籤。)"
            else:
                chat_query += "\n\n(請直接輸出繁體中文答案，不要輸出任何思考過程或 <think> 標籤。)"

            messages.append({"role": "user", "content": chat_query})

            # 過濾 Qwen3 思考標籤
            in_think_block = False
            async for token in _stream_ollama(messages, model=llm_model, usage_tracker=usage_tracker):
                if "<think>" in token:
                    in_think_block = True
                    token = token.split("<think>")[0]
                    if token:
                        full_response += token
                        yield token
                    continue
                if "</think>" in token:
                    in_think_block = False
                    token = token.split("</think>")[-1]
                    if token:
                        full_response += token
                        yield token
                    continue
                if in_think_block:
                    continue
                full_response += token
                yield token

        # 步驟 5：儲存使用者訊息和助手回應至聊天記錄
        add_chat(notebook_id, "user", query)
        add_chat(notebook_id, "assistant", full_response)

        # 步驟 6：更新模型使用統計 (此處只計算 LLM token 消耗量。Embedding token 若在 RAG 過程中消耗，應另外紀錄)
        increment_model_stats(notebook_id, llm_model, "llm", tokens=usage_tracker["tokens"])
        
        # 記錄詳細的問答流程與結果，併入檢索模式與動態過濾統計
        flow_msg = (
            f"使用者提問: {query}，"
            f"{emb_desc}，"
            f"檢索模式: [{rerank_desc}]，"
            f"動態過濾: {filter_desc}{cliff_flag}，"
            f"最終保留切片與分數: [{scores_detail}]，"
            f"{llm_desc}，"
            f"LLM 的回應 (消耗 {usage_tracker['tokens']} token): {full_response}"
        )
        notebook_logger.log_event(
            notebook_id,
            "CHAT_REPLY",
            flow_msg,
        )
    finally:
        await _unload_ollama_model(llm_model)
