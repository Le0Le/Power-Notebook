import sys
import os
import asyncio
from dotenv import load_dotenv

# 解決 Unicode 輸出問題
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 載入 env
load_dotenv()

# 加入路徑
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import llm_service

async def test_model(model_name):
    print("\n" + "-" * 50)
    print(f" 🚀 正在測試模型: {model_name}")
    print("-" * 50)
    
    messages = [
        {"role": "system", "content": "你是一個專業的助手。請務必使用「繁體中文」回答。"},
        {"role": "user", "content": f"你好！請用繁體中文回答我，目前這句對話是由 {model_name} 模型回答的。請回覆一句有活力、簡短的繁體中文招呼語。"}
    ]
    
    response_text = ""
    try:
        async for token in llm_service._stream_mistral(messages, model=model_name):
            print(token, end="", flush=True)
            response_text += token
        print(f"\n\n✓ {model_name} 測試成功！")
        return True
    except Exception as e:
        print(f"\n❌ {model_name} 測試失敗：{e}")
        return False

async def main():
    print("=" * 80)
    print(" 🚀 Mistral AI 多模型連線與對話測試")
    print("=" * 80)
    
    # 檢查 API key 是否存在
    mistral_key = os.environ.get("MISTRAL_API_KEY") or os.environ.get("ministral") or os.environ.get("mistral")
    if not mistral_key:
        print("❌ 錯誤：未在 .env 中找到 ministral 或 MISTRAL_API_KEY 金鑰，請先設定它！")
        return
        
    print(f"API 金鑰已偵測到: {mistral_key[:6]}...{mistral_key[-4:]}")
    
    models = ["mistral-large-latest", "mistral-small-latest", "pixtral-12b-latest"]
    results = {}
    
    for m in models:
        results[m] = await test_model(m)
        
    print("\n" + "=" * 80)
    print(" 📊 Mistral AI 模型測試總結")
    print("=" * 80)
    for m, success in results.items():
        status = "✅ 正常" if success else "❌ 異常"
        print(f" - {m}: {status}")

if __name__ == "__main__":
    asyncio.run(main())

