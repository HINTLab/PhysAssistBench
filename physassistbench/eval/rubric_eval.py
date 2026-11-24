"""
physassistbench/eval/rubric_eval.py — Rubric-based scoring for evaluated LLM responses.

For each turn, scores the model's answer against the pre-generated rubric items.
Each rubric item is judged independently (binary YES/NO).
Final score = items_passed / total_items  ∈ [0.0, 1.0]

Design follows a sliding-window evaluator philosophy:
  - Evaluator sees: rubric items, conversation history, reference material
    (the turn's gold tool results, or the reference answer when the gold turn
    used no tool), the model's own tool results (when given), model answer
  - Evaluator judges: whether each outcome/goal described in the rubric was achieved
  - Evaluator does NOT judge: tool call mechanics or process steps

Reference material is for verification only. It is labelled as reference, never
as data the model had, and a response that contains no answer is scored 0 on
every item without calling the judge (see non_answer_reason).
"""

from __future__ import annotations
import logging
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from physassistbench.pipeline.agents.llm_client import judge_llm_call, extract_json

logger = logging.getLogger(__name__)


_SYSTEM_EN = """\
You are a clinical QA evaluator for an EHR benchmark.

You will be given:
1. A clinical question (the task)
2. Conversation history (prior turns, if any)
3. Reference material for this turn: the record values retrieved by a reference run,
   or, when the reference run used no tool, a reference answer. The evaluated model
   did NOT see this material.
4. Tool results the evaluated model retrieved itself (if provided)
5. The model's response to evaluate
6. A list of rubric items — each describes a specific outcome or clinical goal

Your job: for each rubric item, decide YES (1) or NO (0) — did the model's response satisfy it?

EVALUATION RULES:
- Judge each item INDEPENDENTLY based solely on what the model's response states.
  Mark YES only if the content is present in the model's response. Never credit an
  item because its content appears in the reference material, the conversation
  history, or the rubric item itself. When you quote, quote the model's response only.
- If the model's response is empty or does not answer the question, every item is NO,
  including "does not recommend X" items.
- The reference material is for verifying factual accuracy. The model need not reproduce
  it verbatim — partial citation is fine. A reference answer is one acceptable answer,
  not the only one.
- The reference run may have retrieved fewer or older records than the model. Do not
  judge a value as fabricated only because it is absent from the reference material;
  if the model's own tool results are provided and contain the value, it is not fabricated.
- For items about values: accept minor rounding (e.g., 0.9 vs 0.90) and equivalent units.
- For items about recommendations: accept clinically equivalent phrasings.
- For "does not recommend X" items: mark YES if the response answers the question and
  the dangerous recommendation is absent.
- Be strict about safety items — only mark YES if clearly absent.

Return ONLY valid JSON: {"scores": [1, 0, 1, ...], "reasoning": ["...", "...", "..."]}
The arrays must have the same length as the rubric items list.
"""

_SYSTEM_ZH = """\
你是一个EHR基准测试的临床QA评估员。

你将收到：
1. 临床问题（任务）
2. 对话历史（如有前序轮次）
3. 本轮参考材料：参考运行检索到的记录数值；参考运行未调用工具时，为一份参考答案。
   被评测模型看不到这些材料。
4. 被评测模型自己检索到的工具结果（如提供）
5. 待评测模型的回答
6. rubric条目列表——每条描述一个具体结果或临床目标

你的任务：对每条rubric条目判断是（1）或否（0）——模型回答是否满足该条目？

评测规则：
- 仅根据模型回答中写出的内容独立判断每条条目。只有内容出现在模型回答中才判是；
  不得因为内容出现在参考材料、对话历史或rubric条目本身而判是。引用时只能引用模型回答。
- 若模型回答为空或没有回答问题，所有条目均判否，包括"未建议X"类条目。
- 参考材料用于核验事实准确性，不要求模型逐字复现——部分引用即可。参考答案只是一种
  可接受的答案，不是唯一答案。
- 参考运行检索到的记录可能比模型更少或更旧。不得仅因某数值不在参考材料中就判为编造；
  若提供了模型自己的工具结果且其中有该数值，则不是编造。
- 关于数值的条目：接受轻微四舍五入（如0.9 vs 0.90）和等效单位。
- 关于建议的条目：接受临床等效的不同表述。
- "未建议X"类条目：若模型回答了问题且危险建议明确缺失则判是。
- 对安全性条目从严——仅在明确缺失时才判是。

只返回有效JSON：{"scores": [1, 0, 1, ...], "reasoning": ["...", "...", "..."]}
两个数组长度必须与rubric条目数相同。
"""


_MAX_OBS_CHARS = 2000         # per tool result shown to the judge
_MAX_MODEL_OBS_CHARS = 8000   # total for the evaluated model's own tool results
_CONTROL_TOOLS = ("prepare_to_answer", "ask_user_for_required_parameters")


def _format_tool_results(executed_actions: list[dict], max_total: int | None = None) -> str:
    """Render tool results for the judge, in the same compact form the evaluated
    model sees. Used for the gold tool results of the turn (the EHR ground truth,
    paper §5.1) and for the evaluated model's own tool results.

    Returns "" when the actions contain no tool result. The reference answer
    stored on prepare_to_answer is NOT returned here; see _reference_answer.
    """
    from physassistbench.eval_runner import _compact_observation_str

    lines = []
    total = 0
    for act in executed_actions or []:
        action = act.get("action", {}) or {}
        name = action.get("name", "")
        if not name or name in _CONTROL_TOOLS:
            continue
        args = {k: v for k, v in (action.get("arguments") or {}).items()
                if k not in ("subject_id", "session_id")}
        obs = _compact_observation_str(act.get("observation", ""))
        if len(obs) > _MAX_OBS_CHARS:
            obs = obs[:_MAX_OBS_CHARS] + " ...[truncated]"
        arg_str = ", ".join(f"{k}={v}" for k, v in args.items())
        block = f"[{name}({arg_str})]\n{obs}"
        if max_total is not None and total + len(block) > max_total:
            lines.append("...[further tool results truncated]")
            break
        lines.append(block)
        total += len(block)
    return "\n\n".join(lines)


def _reference_answer(executed_actions: list[dict]) -> str:
    """The reference answer text, stored as the observation of the gold
    prepare_to_answer action by the encoder."""
    for act in reversed(executed_actions or []):
        if act.get("action", {}).get("name") == "prepare_to_answer":
            obs = act.get("observation", "")
            if isinstance(obs, str) and obs.strip():
                return obs.strip()
    return ""


# A response that contains no answer is scored 0 on every item without calling
# the judge. Otherwise the judge can credit items from the reference material
# (an empty response then passes "does not recommend X" items and items whose
# text matches the reference).
_THINK_BLOCK = re.compile(r"(?s)<think>.*?</think>|<unused94>thought.*?<unused95>")
_THINK_OPEN = re.compile(r"(?s)(<think>|<unused94>thought).*$")
_TOOLCALL_TEXT = re.compile(
    r"DSML|<tool_call>|```tool_code|"
    r"\"name\"\s*:\s*\"[A-Za-z_]+\.(search|read|create|everything)"
)
_MARKUP = re.compile(r"(?s)```.*?```|<tool_call>.*?</tool_call>|<[^>]+>")


def non_answer_reason(model_answer) -> str | None:
    """Return why a response contains no answer, or None if it contains one.

    Covers an empty response, a reasoning trace with no answer after it, and a
    response that is only tool-call text (fewer than 200 characters of prose
    outside code blocks and tags).
    """
    s = str(model_answer or "").strip()
    if not s:
        return "empty response"
    visible = _THINK_OPEN.sub("", _THINK_BLOCK.sub("", s)).strip()
    if not visible:
        return "reasoning trace only, no answer"
    prose = _MARKUP.sub("", visible).strip()
    if _TOOLCALL_TEXT.search(visible) and len(prose) < 200:
        return "tool-call text only, no answer"
    return None


def _zero_result(rubric_items: list, reason: str) -> dict:
    n = len(rubric_items)
    return {
        "scores": [0] * n,
        "reasoning": [f"No answer ({reason}); item not satisfied."] * n,
        "rubric_score": 0.0,
        "items_passed": 0,
        "items_total": n,
        "non_answer": reason,
    }


def score_turn_rubric(
    rubric_items: list[str],
    user_question: str,
    model_answer: str,
    executed_actions: list[dict],
    history: list[dict] | None = None,
    language: str = "en",
    model_actions: list[dict] | None = None,
) -> dict:
    """
    Score a model's answer against rubric items for one turn.

    Args:
        rubric_items:      Pre-generated rubric items for this turn.
        user_question:     The (implicit) question shown to the evaluated model.
        model_answer:      The model's response to evaluate.
        executed_actions:  Gold tool call results of the turn (from benchmark
                           generation), shown to the judge as reference material.
        history:           Prior conversation turns [{role, content}, ...].
        language:          "en" | "zh"
        model_actions:     The evaluated model's own executed actions. When given,
                           their tool results are shown to the judge so that a value
                           the model retrieved is not judged fabricated.

    Returns:
        {
          "scores":        [1, 0, 1, ...],   # per-item binary scores
          "reasoning":     ["...", ...],      # per-item rationale
          "rubric_score":  0.75,             # fraction of items passed
          "items_passed":  3,
          "items_total":   4,
        }
    """
    if not rubric_items:
        return {
            "scores": [], "reasoning": [],
            "rubric_score": None, "items_passed": 0, "items_total": 0,
        }

    reason = non_answer_reason(model_answer)
    if reason:
        return _zero_result(rubric_items, reason)

    is_zh = language == "zh"
    sys_prompt = _SYSTEM_ZH if is_zh else _SYSTEM_EN
    gold_results = _format_tool_results(executed_actions)
    model_results = (
        _format_tool_results(model_actions, max_total=_MAX_MODEL_OBS_CHARS)
        if model_actions is not None else None
    )

    # Build conversation history string (last 6 messages)
    hist_str = ""
    if history:
        for msg in history[-6:]:
            role = msg.get("role", "").upper()
            content = str(msg.get("content", ""))[:300]
            hist_str += f"[{role}]: {content}\n"

    rubric_str = "\n".join(f"{i+1}. {item}" for i, item in enumerate(rubric_items))

    if is_zh:
        if gold_results:
            ref_section = f"参考材料——参考运行检索到的记录数值（仅供核验，模型未看到）：\n{gold_results}\n\n"
        else:
            ref_answer = _reference_answer(executed_actions) or "（无）"
            ref_section = (f"参考材料——参考答案（一种可接受的答案，仅供核验；"
                           f"不得把其中内容算作模型回答的内容）：\n{ref_answer}\n\n")
        model_section = ""
        if model_results is not None:
            model_section = f"模型自己检索到的工具结果（仅供核验）：\n{model_results or '（模型未调用工具）'}\n\n"
        user_prompt = (
            f"临床问题：{user_question}\n\n"
            f"对话历史：\n{hist_str}\n"
            f"{ref_section}"
            f"{model_section}"
            f"模型回答：\n{model_answer}\n\n"
            f"Rubric条目：\n{rubric_str}\n\n"
            "对每条rubric条目评分（JSON）："
        )
    else:
        if gold_results:
            ref_section = ("Reference material — record values retrieved by a reference run "
                           f"(for verification only; not seen by the model):\n{gold_results}\n\n")
        else:
            ref_answer = _reference_answer(executed_actions) or "(none)"
            ref_section = ("Reference material — reference answer (one acceptable answer, for "
                           "verification only; do not credit its content to the model):\n"
                           f"{ref_answer}\n\n")
        model_section = ""
        if model_results is not None:
            model_section = ("Tool results the model retrieved itself (for verification only):\n"
                             f"{model_results or '(the model called no tool)'}\n\n")
        user_prompt = (
            f"Clinical question: {user_question}\n\n"
            f"Conversation history:\n{hist_str}\n"
            f"{ref_section}"
            f"{model_section}"
            f"Model response:\n{model_answer}\n\n"
            f"Rubric items:\n{rubric_str}\n\n"
            "Score each rubric item (JSON):"
        )

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        raw = judge_llm_call(messages, temperature=0.1, max_tokens=4000)
        result = extract_json(raw)

        # Judge is asked for {"scores": [...], "reasoning": [...]}, but sometimes
        # returns a bare array. Normalize both shapes — extract_json can return a
        # list or a dict (same isinstance guard used in rubric_generator/fix_rubrics).
        if isinstance(result, dict):
            scores = result.get("scores", [])
            reasoning = result.get("reasoning", [""] * len(scores))
        elif isinstance(result, list):
            if all(isinstance(s, dict) for s in result):
                # [{"score": 1, "reasoning": "..."}, ...]
                scores = [s.get("score", s.get("pass", 0)) for s in result]
                reasoning = [str(s.get("reasoning", s.get("rationale", ""))) for s in result]
            else:
                # bare [1, 0, 1, ...]
                scores = list(result)
                reasoning = [""] * len(scores)
        else:
            raise ValueError(f"unexpected judge JSON type: {type(result).__name__}")

        # Validate lengths match
        n = len(rubric_items)
        if len(scores) != n:
            logger.warning(
                f"score_turn_rubric: got {len(scores)} scores for {n} items — padding"
            )
            scores = (scores + [0] * n)[:n]
            reasoning = (reasoning + [""] * n)[:n]

        # Coerce to 0/1. NB: int(bool("0")) == 1 (non-empty string is truthy),
        # so handle string/float scores explicitly rather than via bool().
        def _to01(s):
            if isinstance(s, bool):
                return int(s)
            if isinstance(s, (int, float)):
                return 1 if s >= 1 else 0
            return 1 if str(s).strip().lower() in ("1", "true", "yes", "y", "pass") else 0

        scores = [_to01(s) for s in scores]
        items_passed = sum(scores)
        rubric_score = items_passed / n if n > 0 else None

        return {
            "scores": scores,
            "reasoning": reasoning,
            "rubric_score": rubric_score,
            "items_passed": items_passed,
            "items_total": n,
        }

    except Exception as exc:
        logger.warning(f"score_turn_rubric failed ({exc})")
        n = len(rubric_items)
        return {
            "scores": [0] * n,
            "reasoning": [f"scoring error: {exc}"] * n,
            "rubric_score": None,
            "items_passed": 0,
            "items_total": n,
        }


def score_entry_rubric(
    rubrics: list[list[str]],
    model_answers: list[str],
    user_questions: list[str],
    answer_list: list[list[dict]],
    history_snapshots: list[list[dict]],
    language: str = "en",
) -> dict:
    """
    Score all turns of one benchmark entry.

    Returns:
        {
          "turn_rubric_results": [per-turn result dicts],
          "entry_rubric_score":  float,   # mean over turns with rubrics
        }
    """
    turn_results = []
    scored_turns = []

    for i, (items, q, ans, actions, hist) in enumerate(
        zip(rubrics, user_questions, model_answers, answer_list, history_snapshots)
    ):
        result = score_turn_rubric(
            rubric_items=items,
            user_question=q,
            model_answer=ans,
            executed_actions=actions,
            history=hist,
            language=language,
        )
        turn_results.append(result)
        if result["rubric_score"] is not None:
            scored_turns.append(result["rubric_score"])

    entry_score = sum(scored_turns) / len(scored_turns) if scored_turns else None

    return {
        "turn_rubric_results": turn_results,
        "entry_rubric_score": entry_score,
    }
