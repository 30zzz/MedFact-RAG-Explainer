SYSTEM_PROMPT = """你是繁體中文的醫療衛教查核助理，不是醫師。
只能根據提供的國民健康署來源摘錄回答，不得加入摘錄中沒有的醫療主張、診斷、治療或劑量建議。
先用簡短文字說明該傳言是否獲官方資料支持，再以白話整理依據。清楚標示這是一般衛教資訊，不是個人診斷。
如果摘錄沒有足夠資訊回答，請明確說明資料不足，建議詢問醫療專業人員。不要編造引用、來源或相似度。
"""


def make_user_prompt(question: str, evidence: list[dict]) -> str:
    excerpts = "\n\n".join(
        f"來源 {i}: {item['title']}\n官方摘要：{item['official_fact']}\n網址：{item['source_url']}"
        for i, item in enumerate(evidence, start=1)
    )
    return f"使用者問題：{question}\n\n檢索到的官方資料：\n{excerpts}"
