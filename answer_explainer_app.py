from __future__ import annotations

import html
import io
import json
import re
from datetime import datetime

import pandas as pd
import streamlit as st

from llm_decision_analyzer import (
    AnalysisParams,
    GenParams,
    analyze_generation,
    get_best_device,
    load_model_bundle,
)

PRODUCT_NAME = "LLM Answer Explainer"

st.set_page_config(
    page_title=PRODUCT_NAME,
    page_icon="🔎",
    layout="wide",
)


@st.cache_resource(show_spinner="Загружаю модель...")
def cached_model(model_name: str, device: str, dtype_mode: str):
    return load_model_bundle(model_name=model_name, device=device, dtype_mode=dtype_mode)


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8-sig")


def clean_token(x: object) -> str:
    return str(x).replace("\n", "\\n").replace("\t", "\\t").strip()


def has_cyrillic(x: str) -> bool:
    return bool(re.search(r"[А-Яа-яЁё]", x))


def is_meaningful_token(x: object) -> bool:
    token = clean_token(x)
    bad = {
        "", ".", ",", ":", ";", "!", "?", "(", ")", "[", "]",
        "**", "**:", ":**", "\\n", "\\n\\n", ".\\n\\n", ":\\n\\n",
    }
    if token in bad:
        return False
    if "�" in token:
        return False
    if len(token) < 4:
        return False
    if not has_cyrillic(token):
        return False
    return True


def prepare_product_branches(branch_table: pd.DataFrame, only_meaningful: bool) -> pd.DataFrame:
    if branch_table.empty:
        return branch_table.copy()

    df = branch_table.copy()
    df["исходный токен"] = df["original_token"].map(clean_token)
    df["альтернатива"] = df["alternative_token"].map(clean_token)
    df["p исходного"] = df["original_prob"].round(4)
    df["p альтернативы"] = df["alternative_prob"].round(4)
    df["неопределенность"] = df["uncertainty"].round(4)
    df["сходство ветвей"] = df["similarity"].round(4)
    df["изменение ответа"] = df["drift"].round(4)
    df["ИКР"] = df["criticality_index"].round(4)

    if only_meaningful:
        df = df[
            df["original_token"].map(is_meaningful_token)
            & df["alternative_token"].map(is_meaningful_token)
        ].copy()

    df = df.sort_values("criticality_index", ascending=False)
    return df[
        [
            "step",
            "исходный токен",
            "альтернатива",
            "p исходного",
            "p альтернативы",
            "неопределенность",
            "сходство ветвей",
            "изменение ответа",
            "ИКР",
            "controlled_original_answer",
            "alternative_answer",
        ]
    ].rename(columns={"step": "шаг"})


def build_explanation(result, product_branches: pd.DataFrame) -> str:
    candidate_count = int(result.decision_table.get("is_candidate", pd.Series(dtype=bool)).sum())
    if product_branches.empty:
        return (
            "Программа не нашла интерпретируемых критических решений. "
            "Это означает, что при выбранных настройках спорные шаги либо отсутствовали, "
            "либо относились к техническим токенам: частям слов, пунктуации или разметке."
        )

    best = product_branches.iloc[0]
    ikr = float(best["ИКР"])
    drift = float(best["изменение ответа"])
    uncertainty = float(best["неопределенность"])
    stability = max(0.0, 1.0 - ikr)

    if ikr >= 0.60:
        level = "высокая"
        meaning = "альтернативный выбор заметно меняет дальнейшее содержание ответа"
    elif ikr >= 0.30:
        level = "средняя"
        meaning = "альтернативный выбор меняет отдельные формулировки или направление объяснения"
    else:
        level = "низкая"
        meaning = "альтернативный выбор почти не меняет общий смысл ответа"

    return (
        f"Найдено спорных шагов генерации: {candidate_count}. "
        f"Наиболее значимое решение найдено на шаге {int(best['шаг'])}: "
        f"модель выбрала токен «{best['исходный токен']}», а ближайшей альтернативой был токен "
        f"«{best['альтернатива']}». Неопределенность выбора составила {uncertainty:.3f}, "
        f"изменение ветви ответа — {drift:.3f}, итоговый ИКР — {ikr:.3f}. "
        f"Критичность этого решения оценивается как {level}: {meaning}. "
        f"Оценка устойчивости ответа по найденному максимуму ИКР: {stability:.3f}."
    )


def build_html_report(result, product_branches: pd.DataFrame, explanation: str) -> bytes:
    rows = []
    for _, row in product_branches.head(10).iterrows():
        rows.append(
            "<tr>"
            f"<td>{int(row['шаг'])}</td>"
            f"<td>{html.escape(str(row['исходный токен']))}</td>"
            f"<td>{html.escape(str(row['альтернатива']))}</td>"
            f"<td>{float(row['неопределенность']):.4f}</td>"
            f"<td>{float(row['изменение ответа']):.4f}</td>"
            f"<td><b>{float(row['ИКР']):.4f}</b></td>"
            "</tr>"
        )
    table_rows = "\n".join(rows) or "<tr><td colspan='6'>Критические решения не найдены</td></tr>"

    prompt = html.escape(result.prompt)
    answer = html.escape(result.main_answer).replace("\n", "<br>")
    expl = html.escape(explanation).replace("\n", "<br>")
    model_name = html.escape(result.model_name)
    stamp = datetime.now().strftime("%d.%m.%Y %H:%M:%S")

    doc = f"""
<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>LLM Answer Explainer Report</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 40px; color: #111; }}
.card {{ border: 1px solid #ddd; border-radius: 14px; padding: 18px; margin: 18px 0; }}
h1, h2 {{ margin-bottom: 8px; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border-bottom: 1px solid #ddd; padding: 10px; text-align: left; }}
th {{ background: #f5f5f5; }}
.muted {{ color: #666; }}
</style>
</head>
<body>
<h1>LLM Answer Explainer</h1>
<p class="muted">Отчет сформирован: {stamp}. Модель: {model_name}</p>
<div class="card"><h2>Запрос пользователя</h2><p>{prompt}</p></div>
<div class="card"><h2>Ответ модели</h2><p>{answer}</p></div>
<div class="card"><h2>Техническое обоснование ответа</h2><p>{expl}</p></div>
<div class="card"><h2>Критические решения генерации</h2>
<table>
<thead><tr><th>Шаг</th><th>Исходный токен</th><th>Альтернатива</th><th>Неопределенность</th><th>Изменение ответа</th><th>ИКР</th></tr></thead>
<tbody>{table_rows}</tbody>
</table>
</div>
</body>
</html>
"""
    return doc.encode("utf-8")


with st.sidebar:
    st.header("Настройки модели")
    model_name = st.selectbox(
        "Модель",
        options=[
            "Qwen/Qwen2.5-1.5B-Instruct",
            "Qwen/Qwen2.5-0.5B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
        ],
        index=0,
    )
    device_default = get_best_device()
    device = st.selectbox("Устройство", options=[device_default, "cpu"] if device_default != "cpu" else ["cpu"])
    dtype_mode = st.selectbox("Тип вычислений", ["auto", "float16", "float32", "bfloat16"], index=0)

    st.header("Генерация")
    max_new_tokens = st.slider("Длина ответа", 32, 320, 160, 8)
    deterministic = st.toggle("Детерминированный режим", value=True)
    temperature = st.slider("temperature", 0.05, 1.50, 0.70, 0.05, disabled=deterministic)
    top_k = st.slider("top_k", 0, 100, 50, 5, disabled=deterministic)
    top_p = st.slider("top_p", 0.10, 1.00, 0.90, 0.05, disabled=deterministic)
    seed = st.number_input("seed", min_value=0, max_value=999999, value=42, step=1)

    st.header("Обоснование")
    display_top_k = st.slider("top-k токенов", 2, 10, 5, 1)
    candidate_margin_threshold = st.slider("Порог спорности", 0.01, 0.50, 0.20, 0.01)
    max_branches = st.slider("Максимум ветвей", 1, 12, 8, 1)
    branch_token_cap = st.slider("Длина ветви", 16, 160, 80, 4)
    only_meaningful = st.toggle("Скрывать технические токены", value=True)

st.title("🔎 LLM Answer Explainer")
st.caption("Программное средство для технического обоснования ответов LLM через анализ критических решений генерации.")

system_prompt = st.text_area(
    "Системная инструкция",
    value=(
        "Ты отвечаешь по-русски, технически точно и без воды. "
        "Объясняй через токены, вероятности, logits, softmax и стратегию декодирования."
    ),
    height=90,
)

prompt = st.text_area(
    "Запрос пользователя",
    value="Объясни, как большая языковая модель принимает решение при генерации ответа.",
    height=120,
)

run = st.button("Сформировать ответ и обоснование", type="primary")

with st.expander("Что считается обоснованием ответа", expanded=False):
    st.markdown(
        """
        Программа не пытается имитировать внутренние рассуждения модели.  
        Под обоснованием понимается технический анализ генерации: какие токены выбирались,
        какие альтернативы имели близкие вероятности и насколько альтернативный выбор менял дальнейший ответ.
        """
    )

if run:
    if not prompt.strip():
        st.error("Введите запрос.")
        st.stop()

    gen_params = GenParams(
        max_new_tokens=max_new_tokens,
        do_sample=not deterministic,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=int(seed),
    )
    analysis_params = AnalysisParams(
        display_top_k=display_top_k,
        candidate_margin_threshold=candidate_margin_threshold,
        max_branches=max_branches,
        branch_token_cap=branch_token_cap,
        branch_greedy=True,
    )

    try:
        bundle = cached_model(model_name, device, dtype_mode)
        with st.spinner("Модель формирует ответ и строит альтернативные ветви..."):
            result = analyze_generation(bundle, prompt, system_prompt, gen_params, analysis_params)
    except Exception as exc:
        st.error("Не удалось выполнить анализ.")
        st.exception(exc)
        st.stop()

    product_branches = prepare_product_branches(result.branch_table, only_meaningful)
    explanation = build_explanation(result, product_branches)

    st.subheader("Ответ модели")
    st.write(result.main_answer or "Модель не сгенерировала текст.")

    st.subheader("Техническое обоснование ответа")
    st.info(explanation)

    if not product_branches.empty:
        best = product_branches.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Максимальный ИКР", f"{float(best['ИКР']):.3f}")
        c2.metric("Изменение ответа", f"{float(best['изменение ответа']):.3f}")
        c3.metric("Устойчивость", f"{max(0.0, 1.0 - float(best['ИКР'])):.3f}")

    tab1, tab2, tab3 = st.tabs(["Критические решения", "Альтернативные ветви", "Техническая таблица"])

    with tab1:
        if product_branches.empty:
            st.warning("Интерпретируемых критических решений не найдено. Попробуй увеличить порог спорности.")
        else:
            st.dataframe(
                product_branches.drop(columns=["controlled_original_answer", "alternative_answer"]),
                use_container_width=True,
            )

    with tab2:
        if product_branches.empty:
            st.info("Нет ветвей для отображения.")
        else:
            for i, row in product_branches.head(5).iterrows():
                with st.expander(
                    f"Шаг {int(row['шаг'])}: {row['исходный токен']} → {row['альтернатива']} | ИКР={float(row['ИКР']):.3f}",
                    expanded=(i == product_branches.index[0]),
                ):
                    st.markdown("**Контрольная ветвь:**")
                    st.write(row["controlled_original_answer"])
                    st.markdown("**Альтернативная ветвь:**")
                    st.write(row["alternative_answer"])

    with tab3:
        st.dataframe(result.decision_table, use_container_width=True)

    st.subheader("Экспорт")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    c1, c2, c3 = st.columns(3)
    c1.download_button(
        "Скачать отчет HTML",
        data=build_html_report(result, product_branches, explanation),
        file_name=f"llm_answer_explanation_{stamp}.html",
        mime="text/html",
    )
    c2.download_button(
        "Скачать критические решения CSV",
        data=df_to_csv_bytes(product_branches),
        file_name=f"critical_decisions_{stamp}.csv",
        mime="text/csv",
    )
    payload = {
        "model_name": result.model_name,
        "prompt": result.prompt,
        "system_prompt": result.system_prompt,
        "main_answer": result.main_answer,
        "explanation": explanation,
        "critical_decisions": product_branches.to_dict(orient="records"),
    }
    c3.download_button(
        "Скачать JSON",
        data=json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name=f"llm_answer_explanation_{stamp}.json",
        mime="application/json",
    )
else:
    st.info("Введи запрос и нажми «Сформировать ответ и обоснование». Первый запуск дольше из-за загрузки модели.")
