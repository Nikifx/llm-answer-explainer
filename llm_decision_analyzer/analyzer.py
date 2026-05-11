"""Core logic: generation, token decision analysis and branch criticality."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import pandas as pd
import torch
from transformers import set_seed

from .metrics import combined_similarity, lexical_stats
from .model_loader import ModelBundle


@dataclass
class GenParams:
    max_new_tokens: int = 80
    do_sample: bool = True
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    seed: int | None = 42


@dataclass
class AnalysisParams:
    display_top_k: int = 5
    candidate_margin_threshold: float = 0.15
    max_branches: int = 5
    branch_token_cap: int = 60
    branch_greedy: bool = True


@dataclass
class DecisionRecord:
    step: int
    chosen_token: str
    chosen_token_id: int
    chosen_prob: float
    top1_token: str
    top1_prob: float
    top2_token: str
    top2_prob: float
    probability_margin: float
    uncertainty: float
    top_alternatives: str
    is_candidate: bool


@dataclass
class BranchRecord:
    step: int
    original_token: str
    alternative_token: str
    original_prob: float
    alternative_prob: float
    probability_margin: float
    uncertainty: float
    similarity: float
    drift: float
    criticality_index: float
    controlled_original_answer: str
    alternative_answer: str


@dataclass
class AnalysisResult:
    model_name: str
    prompt: str
    system_prompt: str
    generation_params: dict[str, Any]
    analysis_params: dict[str, Any]
    main_answer: str
    decision_table: pd.DataFrame
    branch_table: pd.DataFrame
    answer_stats: dict[str, float | int]


def _safe_token_text(tokenizer, token_id: int) -> str:
    text = tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False)
    text = text.replace("\n", "\\n").replace("\t", "\\t")
    return text


def _build_chat_input_ids(tokenizer, user_prompt: str, system_prompt: str, device: str) -> torch.Tensor:
    messages = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": user_prompt.strip()})

    # Qwen Instruct has a chat template. Fallback keeps the app compatible with
    # simple causal models.
    if getattr(tokenizer, "chat_template", None):
        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        )
        input_ids = encoded["input_ids"]
    else:
        fallback_prompt = ""
        if system_prompt.strip():
            fallback_prompt += f"Системная инструкция: {system_prompt.strip()}\n"
        fallback_prompt += f"Пользователь: {user_prompt.strip()}\nАссистент:"
        input_ids = tokenizer(fallback_prompt, return_tensors="pt")["input_ids"]

    return input_ids.to(device)


def _generate_kwargs(params: GenParams, tokenizer, *, scores: bool = True) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "max_new_tokens": int(params.max_new_tokens),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "renormalize_logits": True,
    }
    if scores:
        kwargs.update(return_dict_in_generate=True, output_scores=True)

    if params.do_sample:
        kwargs.update(
            do_sample=True,
            temperature=float(params.temperature),
            top_p=float(params.top_p),
        )
        # top_k=0 in transformers means no top-k filtering for many models, but
        # keeping it optional avoids surprising behavior across versions.
        if int(params.top_k) > 0:
            kwargs["top_k"] = int(params.top_k)
    else:
        kwargs["do_sample"] = False
    return kwargs


def _branch_generate_kwargs(
    tokenizer,
    max_new_tokens: int,
    *,
    greedy: bool,
    base_params: GenParams,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "renormalize_logits": True,
        "return_dict_in_generate": False,
        "output_scores": False,
    }
    if greedy:
        kwargs["do_sample"] = False
    else:
        kwargs.update(
            do_sample=base_params.do_sample,
            temperature=float(base_params.temperature),
            top_p=float(base_params.top_p),
        )
        if int(base_params.top_k) > 0:
            kwargs["top_k"] = int(base_params.top_k)
    return kwargs


def _compute_uncertainty(top1_prob: float, top2_prob: float) -> tuple[float, float]:
    """Return (absolute margin, relative uncertainty).

    Uncertainty is high when the two best options are close. It is computed as
    1 - relative_margin, where relative_margin = (p1 - p2) / p1.
    """
    top1_prob = max(float(top1_prob), 1e-12)
    top2_prob = max(float(top2_prob), 0.0)
    margin = max(0.0, top1_prob - top2_prob)
    uncertainty = 1.0 - min(1.0, margin / top1_prob)
    return margin, uncertainty


def _top_alternative_id(top_ids: list[int], chosen_id: int) -> int | None:
    for token_id in top_ids:
        if int(token_id) != int(chosen_id):
            return int(token_id)
    return None


def analyze_generation(
    bundle: ModelBundle,
    prompt: str,
    system_prompt: str = "Ты отвечаешь кратко, точно и по-русски.",
    gen_params: GenParams | None = None,
    analysis_params: AnalysisParams | None = None,
) -> AnalysisResult:
    """Generate an answer and analyze critical token decisions."""
    gen_params = gen_params or GenParams()
    analysis_params = analysis_params or AnalysisParams()

    if gen_params.seed is not None:
        set_seed(int(gen_params.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(gen_params.seed))

    tokenizer = bundle.tokenizer
    model = bundle.model
    device = bundle.device

    input_ids = _build_chat_input_ids(tokenizer, prompt, system_prompt, device)
    input_len = input_ids.shape[1]

    with torch.inference_mode():
        outputs = model.generate(
            input_ids=input_ids,
            **_generate_kwargs(gen_params, tokenizer, scores=True),
        )

    sequence = outputs.sequences[0]
    generated_ids = sequence[input_len:]
    main_answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()

    # Build token decision table.
    records: list[DecisionRecord] = []
    alt_by_step: dict[int, tuple[int, float]] = {}

    for step_idx, score_tensor in enumerate(outputs.scores):
        if step_idx >= len(generated_ids):
            break

        # Scores are generation scores/logits after processors. Softmax gives
        # the distribution used by the selected decoding strategy.
        scores = score_tensor[0].detach().float()
        probs = torch.softmax(scores, dim=-1)

        k = min(max(2, int(analysis_params.display_top_k)), probs.shape[-1])
        top_probs_tensor, top_ids_tensor = torch.topk(probs, k=k)
        top_probs = [float(x) for x in top_probs_tensor.cpu().tolist()]
        top_ids = [int(x) for x in top_ids_tensor.cpu().tolist()]

        chosen_id = int(generated_ids[step_idx].item())
        chosen_prob = float(probs[chosen_id].item())

        top1_id, top2_id = top_ids[0], top_ids[1]
        top1_prob, top2_prob = top_probs[0], top_probs[1]
        margin, uncertainty = _compute_uncertainty(top1_prob, top2_prob)

        alternative_id = _top_alternative_id(top_ids, chosen_id)
        alternative_prob = float(probs[alternative_id].item()) if alternative_id is not None else 0.0
        if alternative_id is not None:
            alt_by_step[step_idx + 1] = (alternative_id, alternative_prob)

        top_alternatives = []
        for rank, (tok_id, prob) in enumerate(zip(top_ids, top_probs), start=1):
            mark = "*" if tok_id == chosen_id else ""
            top_alternatives.append(
                f"{rank}. {mark}{_safe_token_text(tokenizer, tok_id)!r}: {prob:.4f}"
            )

        is_candidate = bool(margin <= float(analysis_params.candidate_margin_threshold))

        records.append(
            DecisionRecord(
                step=step_idx + 1,
                chosen_token=_safe_token_text(tokenizer, chosen_id),
                chosen_token_id=chosen_id,
                chosen_prob=chosen_prob,
                top1_token=_safe_token_text(tokenizer, top1_id),
                top1_prob=top1_prob,
                top2_token=_safe_token_text(tokenizer, top2_id),
                top2_prob=top2_prob,
                probability_margin=margin,
                uncertainty=uncertainty,
                top_alternatives=" | ".join(top_alternatives),
                is_candidate=is_candidate,
            )
        )

    decision_table = pd.DataFrame([asdict(r) for r in records])

    # Candidate branches: prioritize high uncertainty and small margin.
    candidates = [r for r in records if r.is_candidate and r.step in alt_by_step]
    candidates.sort(key=lambda r: (r.uncertainty, -r.probability_margin), reverse=True)
    candidates = candidates[: int(analysis_params.max_branches)]

    branch_records: list[BranchRecord] = []
    for candidate in candidates:
        step_idx = candidate.step - 1
        alt_id, alt_prob = alt_by_step[candidate.step]

        # Prefix includes the original prompt and already generated tokens before
        # the analyzed step. Then either the original token or the alternative
        # token is forced. This makes the branch comparison controlled: both
        # continuations use the same branch decoding mode.
        prefix_before_step = sequence[: input_len + step_idx]
        orig_prefix = torch.cat(
            [
                prefix_before_step,
                torch.tensor(
                    [candidate.chosen_token_id],
                    device=sequence.device,
                    dtype=sequence.dtype,
                ),
            ]
        ).unsqueeze(0).to(device)
        alt_prefix = torch.cat(
            [
                prefix_before_step,
                torch.tensor([alt_id], device=sequence.device, dtype=sequence.dtype),
            ]
        ).unsqueeze(0).to(device)

        remaining_from_main = max(1, len(generated_ids) - step_idx - 1)
        branch_new_tokens = min(int(analysis_params.branch_token_cap), remaining_from_main)
        branch_kwargs = _branch_generate_kwargs(
            tokenizer,
            branch_new_tokens,
            greedy=bool(analysis_params.branch_greedy),
            base_params=gen_params,
        )

        if gen_params.seed is not None:
            set_seed(int(gen_params.seed) + candidate.step)
        with torch.inference_mode():
            orig_sequence = model.generate(
                input_ids=orig_prefix,
                **branch_kwargs,
            )[0]

        if gen_params.seed is not None:
            # Use the same seed for the alternative branch when sampling is
            # enabled. The goal is to isolate the effect of the replaced token.
            set_seed(int(gen_params.seed) + candidate.step)
        with torch.inference_mode():
            alt_sequence = model.generate(
                input_ids=alt_prefix,
                **branch_kwargs,
            )[0]

        orig_generated_ids = orig_sequence[input_len:]
        alt_generated_ids = alt_sequence[input_len:]
        orig_answer = tokenizer.decode(
            orig_generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        alt_answer = tokenizer.decode(
            alt_generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

        similarity = combined_similarity(orig_answer, alt_answer)
        drift = 1.0 - similarity
        criticality_index = candidate.uncertainty * drift

        branch_records.append(
            BranchRecord(
                step=candidate.step,
                original_token=candidate.chosen_token,
                alternative_token=_safe_token_text(tokenizer, alt_id),
                original_prob=candidate.chosen_prob,
                alternative_prob=alt_prob,
                probability_margin=candidate.probability_margin,
                uncertainty=candidate.uncertainty,
                similarity=similarity,
                drift=drift,
                criticality_index=criticality_index,
                controlled_original_answer=orig_answer,
                alternative_answer=alt_answer,
            )
        )

    branch_table = pd.DataFrame([asdict(r) for r in branch_records])
    if not branch_table.empty:
        branch_table = branch_table.sort_values("criticality_index", ascending=False).reset_index(drop=True)

    return AnalysisResult(
        model_name=bundle.model_name,
        prompt=prompt,
        system_prompt=system_prompt,
        generation_params=asdict(gen_params),
        analysis_params=asdict(analysis_params),
        main_answer=main_answer,
        decision_table=decision_table,
        branch_table=branch_table,
        answer_stats=lexical_stats(main_answer),
    )
