# MedFact RAG Explainer

> 一個具備來源引用高亮與檢索相似度顯示的醫療衛教查核 RAG 系統，使用國民健康署公開資料；資料不足時會拒答，不能取代醫療專業人員。

目前提供可本機執行的 MVP。示範知識庫收錄 8 則有官方來源連結的衛教摘要；正式研究或公開展示前，應依 `data/raw_rumors.json` 的欄位格式擴充並人工核對至 30–50 篇。

## 功能

- 以繁體中文語意向量檢索官方衛教資料，使用 FAISS 取得 Top-3。
- 顯示來源原文連結、發布日期、相似度分數，並在依據摘錄中標示關鍵句。
- Top-1 分數低於可調閾值時拒答，不讓模型回答缺少官方依據的問題。
- 未設定 API 金鑰時，以檢索到的官方摘要作為回答；可選擇設定 OpenAI API，讓模型只依據檢索來源整理文字。
- Streamlit 雙欄介面，含一鍵示範問題與使用提醒。

## 系統架構

```mermaid
graph LR
    A[使用者問題] --> B[多語語意向量化]
    C[(國健署來源摘要 JSON)] --> D[FAISS 向量索引]
    B --> D
    D --> E{Top-1 相似度閾值}
    E -->|低於閾值| F[拒答並建議詢問專業人員]
    E -->|通過| G[官方摘要或受限 LLM 整理]
    D --> H[Top-3 來源與分數]
    G --> I[Streamlit 雙欄介面]
    H --> I
```

| 區域 | 實作 |
|---|---|
| 前端 | Streamlit |
| Embedding | `intfloat/multilingual-e5-small`，適用多語含中文檢索 |
| 向量索引 | FAISS `IndexFlatIP`，使用正規化向量計算 cosine similarity |
| 生成 | 可選 OpenAI Chat Completions API；無金鑰時採官方摘要抽取式回答 |
| 資料 | JSON 格式官方來源摘要，人工維護來源及日期 |

## 快速開始

需要 Python 3.10 或更新版本。

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux：source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

首次啟動會下載 embedding 模型並建立 FAISS 索引；模型與產生的索引不會提交到 Git。之後會重用本機索引。

若要自行重建索引：

```bash
python -m src.ingest
```

如需選用 OpenAI API，先在本機環境設定 `OPENAI_API_KEY`；可用 `OPENAI_MODEL` 指定模型，並以 `RAG_MIN_SIMILARITY` 設定拒答閾值（預設 `0.45`）。不要將金鑰提交到 GitHub。未設定金鑰仍可使用檢索及官方摘要回答。

## 資料格式與來源

每筆記錄包含 `id`、`title`、`rumor_claim`、`official_fact`、`source_url` 與 `publish_date`；`key_evidence` 用於介面高亮。示範摘要已縮寫，應以官方頁面為準。

示範資料引用衛生福利部國民健康署「保健闢謠」及相關衛教頁面。文章日期見 `data/raw_rumors.json`；醫療衛教資訊可能更新，請在正式使用時逐筆開啟來源複核、記錄檢索日期及內容版本。

## 部署

此專案可部署到 Streamlit Community Cloud：將程式推送到 GitHub、在 Streamlit Community Cloud 選取 repository 與 `app.py`，並在應用程式設定中放入 `OPENAI_API_KEY`（如需生成回答）。索引會在第一次啟動時建立，因此部署冷啟動時間取決於模型下載與主機資源。Streamlit Cloud 部署與公開 URL 尚未設定。

## 安全與限制

- 此工具是一般健康資訊查核示範，不能提供個人診斷或治療建議；急症請直接就醫。
- 相似度是向量檢索分數，不是回答正確率，也未經臨床校準。閾值必須用獨立查詢集評估後再調整。
- 示範知識庫目前只有 8 篇，無法覆蓋完整健康議題。資料集不足或相似度過低時系統會拒答。
- 啟用 LLM 時，問題及檢索到的摘要會傳送至所設定的 API 供處理；不要輸入可識別個人的資料。
- 請人工審核新增的來源、摘要、日期，以及模型輸出；不要將模型生成文字當成醫囑。

## Future Research Directions

1. **Chunking 策略與醫療檢索品質：** 比較固定長度切塊與語意切塊在衛教長文檢索上的 Recall、Precision 與 MRR。
2. **多模態謠言辨識：** 結合 OCR 與視覺語言模型，研究通訊軟體長輩圖或健康資訊截圖的圖文一致性查核。
3. **臨床決策支援與衛教延伸：** 探討來源引用與拒答機制在門診後衛教或護理交班檢索的適用範圍，並建立隱私與臨床安全評估。

## 專案結構

```text
MedFact-RAG-Explainer/
├── data/
│   ├── raw_rumors.json
│   └── vector_store/          # 啟動時產生；不提交模型索引
├── src/
│   ├── ingest.py
│   ├── rag_engine.py
│   └── prompts.py
├── assets/
├── app.py
├── requirements.txt
└── README.md
```
