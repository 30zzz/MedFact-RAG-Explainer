from __future__ import annotations

import html
import os

import streamlit as st

from src.rag_engine import RAGEngine

st.set_page_config(
    page_title="MedFact｜醫療謠言查核",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .hero { padding: 1.25rem 1.5rem; border-radius: 18px; color: #fff;
              background: linear-gradient(115deg,#12695f,#31a18d); margin-bottom: 1.2rem; }
      .hero h1 { margin: 0 0 .35rem 0; font-size: 2rem; }
      .hero p { margin: 0; opacity: .94; }
      .evidence { padding: .8rem 1rem; border: 1px solid #dce9e4; border-radius: 12px;
                  background: #fff; margin: .55rem 0; }
      .evidence mark { background: #d4f4a7; color: #193522; padding: .05rem .12rem; }
      .muted { color: #62736e; font-size: .9rem; }
      div[data-testid="stMetric"] { background: #fff; padding: .8rem; border-radius: 12px; }
    </style>
    <div class="hero"><h1>🩺 MedFact｜醫療謠言查核</h1>
    <p>從官方衛教來源檢索依據，顯示相似度，資料不足時明確拒答。</p></div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("查核範圍")
    st.write("目前示範知識庫收錄 8 則國民健康署衛教資料。")
    st.caption("相似度是檢索排序分數，不是醫療信心或診斷正確率。")
    st.divider()
    st.subheader("使用提醒")
    st.write("本工具提供一般衛教資料，不能代替醫師診斷、治療或個人化建議。請勿輸入姓名、病歷號等個人資料。")
    st.caption("若設定 OPENAI_API_KEY，符合閾值的問題會送往 OpenAI API；否則使用官方摘要作為回答。")

@st.cache_resource(show_spinner="載入繁體中文語意模型與 FAISS 索引…")
def get_engine() -> RAGEngine:
    return RAGEngine()

try:
    engine = get_engine()
except Exception as exc:
    st.error("知識庫或語意模型載入失敗，請確認套件安裝及網路可下載模型後重新啟動。")
    st.exception(exc)
    st.stop()

st.markdown("### 一鍵查核")
examples = [
    "檸檬水可以改變酸性體質、預防癌症嗎？",
    "蜂蜜檸檬水真的能抗癌嗎？",
    "檸檬、薑和醋可以打通阻塞的血管嗎？",
    "隔夜茶會致癌嗎？",
]
button_columns = st.columns(4)
for column, example in zip(button_columns, examples):
    if column.button(example, use_container_width=True):
        st.session_state["question_draft"] = example
        st.rerun()

left, right = st.columns([1.05, 0.95], gap="large")
with left:
    st.subheader("輸入健康傳言")
    with st.form("rumor_form", clear_on_submit=False):
        question = st.text_area(
            "想查核的說法",
            value=st.session_state.get("question_draft", ""),
            placeholder="例如：喝檸檬水能改變酸性體質防癌嗎？",
            height=110,
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("查核這則說法", type="primary", use_container_width=True)

    if submitted and question.strip():
        with st.spinner("正在比對官方資料…"):
            result = engine.answer(question.strip())
        st.session_state["last_question"] = question.strip()
        st.session_state["last_result"] = result

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        st.markdown("#### 查核結果")
        st.chat_message("user").write(st.session_state["last_question"])
        badge = "資料不足，已拒答" if result["refused"] else "找到相符官方資料"
        st.chat_message("assistant").markdown(f"**{badge}**\n\n{result['answer']}")
        if not result["refused"] and result["mode"] == "official-extract":
            st.caption("目前未設定 LLM API 金鑰；回答直接整理自最相符的官方摘要。")
        elif not result["refused"]:
            st.caption("回答由模型依檢索到的官方摘要生成，請以來源原文為準。")

with right:
    st.subheader("可解釋性儀表板")
    if "last_result" not in st.session_state:
        st.info("送出問題後，這裡會列出相似度最高的官方資料與引用依據。")
    else:
        result = st.session_state["last_result"]
        if result["matches"]:
            best = result["matches"][0]
            metric_columns = st.columns(2)
            metric_columns[0].metric("Top-1 相似度", f"{best['similarity']:.3f}")
            metric_columns[1].metric("拒答閾值", f"{engine.threshold:.2f}")
            st.caption("分數為正規化向量的 cosine similarity，僅供檢索排序與閾值判斷。")
            for rank, item in enumerate(result["matches"], start=1):
                title = html.escape(item["title"])
                fact = html.escape(item["official_fact"])
                key_evidence = item.get("key_evidence", "")
                if key_evidence and key_evidence in item["official_fact"]:
                    fact = fact.replace(
                        html.escape(key_evidence),
                        f"<mark>{html.escape(key_evidence)}</mark>",
                        1,
                    )
                url = html.escape(item["source_url"], quote=True)
                st.markdown(
                    f"<div class='evidence'><b>Top-{rank}｜{title}</b>"
                    f"<div class='muted'>相似度 {item['similarity']:.3f}　·　發布日期 {html.escape(item['publish_date'])}</div>"
                    f"<p>{fact}</p><a href='{url}' target='_blank' rel='noopener'>查看國健署原文 ↗</a></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.warning("知識庫沒有可列出的檢索結果。")

st.divider()
st.caption("MedFact RAG · 示範用途 · 來源文章日期與建議可能更新，使用前請開啟官方原文確認。")
