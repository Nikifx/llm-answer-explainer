"""Minimal Kaggle/Colab demo without Streamlit.

Usage in Kaggle Notebook:
1. Turn on GPU: Notebook settings -> Accelerator -> GPU.
2. Run:
   !pip install -q transformers accelerate torch pandas sentencepiece protobuf
3. Copy this file or run the cells below.
"""

from __future__ import annotations

from llm_decision_analyzer import AnalysisParams, GenParams, analyze_generation, load_model_bundle


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

bundle = load_model_bundle(MODEL_NAME)

result = analyze_generation(
    bundle=bundle,
    prompt="Объясни, как большая языковая модель принимает решение при генерации ответа.",
    system_prompt="Ты отвечаешь кратко, точно и по-русски. Не выдумывай факты.",
    gen_params=GenParams(
        max_new_tokens=80,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.9,
        seed=42,
    ),
    analysis_params=AnalysisParams(
        display_top_k=5,
        candidate_margin_threshold=0.15,
        max_branches=5,
        branch_token_cap=60,
        branch_greedy=True,
    ),
)

print("MAIN ANSWER:\n", result.main_answer)
print("\nDECISION TABLE HEAD:")
print(result.decision_table.head(20).to_string(index=False))
print("\nBRANCH TABLE:")
print(result.branch_table.to_string(index=False))

result.decision_table.to_csv("decisions.csv", index=False)
result.branch_table.to_csv("branches.csv", index=False)
print("\nSaved decisions.csv and branches.csv")
