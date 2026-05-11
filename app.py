from __future__ import annotations

import io
import json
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


st.set_page_config(
    page_title="LLM Critical Decision Analyzer",
    page_icon="🧠",
    layout="wide",
)


@st.cache_resource(show_spinner="Загружаю модель...")
def cached_model(model_name: str, device: str, dtype_mode: str):
    return load_model_bundle(model_name=model_name, device=device, dtype_mode=dtype_mode)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8-sig")


def result_to_json_bytes(result) -> bytes:
    payload = {
        "model_name": result.model_name,
        "prompt": result.prompt,
        "system_prompt": result.system_prompt,
        "generation_params": result.generation_params,
        "analysis_params": result.analysis_params,
        "main_answer": result.main_answer,
        "answer_stats": result.answer_stats,
        "decision_table": result.decision_table.to_dict(orient="records"),
        "branch_table": result.branch_table.to_dict(orient="records"),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


st.title("LLM Critical Decision Analyzer")
st.caption(
    "Программное средство для выявления критических токенов в процессе генерации ответа LLM."
)

with st.sidebar:
    st.header("Модель")
    model_name = st.selectbox(
        "Hugging Face model",
        options=[
            "Qwen/Qwen2.5-0.5B-Instruct",
            "Qwen/Qwen2.5-1.5B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
        ],
        index=0,
        help="Для Kaggle/локального запуска начни с 0.5B. 1.5B качественнее, но тяжелее.",
    )
    device_default = get_best_device()
    device = st.selectbox(
        "Устройство",
        options=[device_default, "cpu"] if device_default != "cpu" else ["cpu"],
        index=0,
    )
    dtype_mode = st.selectbox(
        "Тип вычислений",
        options=["auto", "float16", "float32", "bfloat16"],
        index=0,
    )

    st.header("Генерация")
    max_new_tokens = st.slider("max_new_tokens", 16, 256, 80, 8)
    do_sample = st.toggle("Sampling", value=True)
    temperature = st.slider("temperature", 0.05, 1.50, 0.70, 0.05, disabled=not do_sample)
    top_k = st.slider("top_k", 0, 100, 50, 5, disabled=not do_sample)
    top_p = st.slider("top_p", 0.10, 1.00, 0.90, 0.05, disabled=not do_sample)
    seed = st.number_input("seed", min_value=0, max_value=999999, value=42, step=1)

    st.header("Анализ критичности")
    display_top_k = st.slider("Сколько top-токенов показывать", 2, 10, 5, 1)
    candidate_margin_threshold = st.slider(
        "Порог спорного выбора: p1 - p2 ≤",
        0.01,
        0.50,
        0.15,
        0.01,
        help="Чем меньше разница между двумя лучшими токенами, тем выше неопределенность выбора.",
    )
    max_branches = st.slider("Максимум альтернативных ветвей", 1, 10, 5, 1)
    branch_token_cap = st.slider("Максимум токенов в альтернативной ветви", 8, 128, 60, 4)
    branch_greedy = st.toggle(
        "Альтернативные ветви продолжать greedy-методом",
        value=True,
        help="Greedy-продолжение уменьшает случайность и лучше изолирует влияние принудительно замененного токена.",
    )

system_prompt = st.text_area(
    "Системная инструкция",
    value="Ты отвечаешь кратко, точно и по-русски. Не выдумывай факты.",
    height=80,
)

prompt = st.text_area(
    "Пользовательский запрос",
    value="Объясни, как большая языковая модель принимает решение при генерации ответа.",
    height=120,
)

run = st.button("Сгенерировать и проанализировать", type="primary")

with st.expander("Как считается индекс критичности", expanded=False):
    st.markdown(
        """
        Для каждого шага генерации программа смотрит top-k вероятных токенов.

        **Неопределенность выбора** считается высокой, если две лучшие вероятности близки:

        `U = 1 - (p1 - p2) / p1`

        Затем программа строит альтернативную ветвь: вместо выбранного токена принудительно подставляется ближайшая альтернатива, после чего текст продолжается моделью.

        **Отличие ветви**:

        `D = 1 - similarity(main_answer, alternative_answer)`

        Итоговый показатель:

        `IKR = U × D`

        Чем выше IKR, тем более критичным считается шаг генерации.
        """
    )

if run:
    if not prompt.strip():
        st.error("Введите пользовательский запрос.")
        st.stop()

    gen_params = GenParams(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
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
        branch_greedy=branch_greedy,
    )

    try:
        bundle = cached_model(model_name, device, dtype_mode)
        with st.spinner("Генерирую основной ответ и строю альтернативные ветви..."):
            result = analyze_generation(
                bundle=bundle,
                prompt=prompt,
                system_prompt=system_prompt,
                gen_params=gen_params,
                analysis_params=analysis_params,
            )
    except Exception as exc:  # noqa: BLE001 - Streamlit should show a readable error.
        st.error("Ошибка при запуске анализа.")
        st.exception(exc)
        st.stop()

    st.success("Анализ завершен")

    st.subheader("Основной ответ модели")
    st.write(result.main_answer if result.main_answer else "Ответ пустой или модель сразу выдала EOS.")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Слов", result.answer_stats.get("word_count", 0))
    col2.metric("Уникальных слов", result.answer_stats.get("unique_word_count", 0))
    col3.metric("Доля уникальных", f"{result.answer_stats.get('unique_ratio', 0):.2f}")
    col4.metric("Повторов", result.answer_stats.get("repeat_count", 0))

    st.subheader("Таблица решений по токенам")
    st.dataframe(result.decision_table, use_container_width=True)

    st.subheader("Критические альтернативные ветви")
    if result.branch_table.empty:
        st.info(
            "Кандидатов не найдено. Увеличь порог спорного выбора или max_new_tokens."
        )
    else:
        st.dataframe(result.branch_table, use_container_width=True)

        best = result.branch_table.iloc[0]
        st.markdown("### Самый критичный найденный шаг")
        st.markdown(
            f"**Шаг:** {int(best['step'])}  \n"
            f"**Исходный токен:** `{best['original_token']}`  \n"
            f"**Альтернатива:** `{best['alternative_token']}`  \n"
            f"**ИКР:** `{best['criticality_index']:.4f}`  \n"
            f"**Сходство ветвей:** `{best['similarity']:.4f}`"
        )
        st.markdown("**Контрольная ветвь с исходным токеном:**")
        st.write(best["controlled_original_answer"])
        st.markdown("**Альтернативная ветвь:**")
        st.write(best["alternative_answer"])

    st.subheader("Экспорт")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dl1, dl2, dl3 = st.columns(3)
    dl1.download_button(
        "Скачать decisions.csv",
        data=dataframe_to_csv_bytes(result.decision_table),
        file_name=f"decisions_{stamp}.csv",
        mime="text/csv",
    )
    dl2.download_button(
        "Скачать branches.csv",
        data=dataframe_to_csv_bytes(result.branch_table),
        file_name=f"branches_{stamp}.csv",
        mime="text/csv",
    )
    dl3.download_button(
        "Скачать полный result.json",
        data=result_to_json_bytes(result),
        file_name=f"analysis_result_{stamp}.json",
        mime="application/json",
    )
else:
    st.info("Задай запрос и нажми кнопку анализа. Первый запуск будет дольше из-за загрузки модели.")
