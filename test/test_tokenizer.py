"""
模型 Tokenizer 標記長度與嵌入測試腳本 (test_tokenizer.py)

本檔案的功用：
測試與驗證各模型 API 的 Token 統計功能以及基礎 Embedding 呼叫。
測試內容包含：
1. 測試 Gemini 嵌入模型 (gemini-embedding-2) 並取得輸出欄位。
2. 測試 Ollama 嵌入模型 (預設 bge-m3) 並驗證返回的 usage.total_tokens 資訊。
3. 測試 Gemini Flash 串流生成 (gemini-3.5-flash) 中的 usage_metadata 統計。
4. 測試 Ollama 串流生成 (預設 qwen2.5:1.5b) 中的 usage.total_tokens 統計。
"""

import asyncio
from google import genai
import openai
from dotenv import load_dotenv
import os

load_dotenv()
gemini_key = os.environ.get("GEMINI_API_KEY")

async def test():
    # Gemini 向量嵌入測試
    try:
        if gemini_key:
            client = genai.Client(api_key=gemini_key)
            res = client.models.embed_content(model='gemini-embedding-2', contents='test')
            print("Gemini embed fields:", dir(res))
    except Exception as e:
        print("Gemini embed error:", e)
        
    # Ollama 向量嵌入與 Token 統計測試
    try:
        client = openai.OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
        res = client.embeddings.create(model='bge-m3', input='test')
        print("Ollama embed usage:", hasattr(res, 'usage'), res.usage.total_tokens if hasattr(res, 'usage') and res.usage else 'None')
    except Exception as e:
        print("Ollama embed error:", e)

    # Gemini 串流生成與 Token 統計測試
    try:
        if gemini_key:
            client = genai.Client(api_key=gemini_key)
            res = client.models.generate_content_stream(model='gemini-3.5-flash', contents='test')
            for chunk in res:
                if hasattr(chunk, 'usage_metadata') and chunk.usage_metadata:
                    print("Gemini stream usage:", chunk.usage_metadata.total_token_count)
    except Exception as e:
        print("Gemini stream error:", e)

    # Ollama 串流生成與 Token 統計測試
    try:
        client = openai.OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
        res = client.chat.completions.create(model='qwen2.5:1.5b', messages=[{"role": "user", "content": "test"}], stream=True, stream_options={"include_usage": True})
        for chunk in res:
            if hasattr(chunk, 'usage') and chunk.usage:
                print("Ollama stream usage:", chunk.usage.total_tokens)
    except Exception as e:
        print("Ollama stream error:", e)

if __name__ == "__main__":
    asyncio.run(test())
