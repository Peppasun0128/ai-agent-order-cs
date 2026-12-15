import json
from pathlib import Path

from jsonschema import ValidationError, validate

from common.prompts import system_prompt
from common.tool_schema import TOOLS

TOOL_INDEX = {tool["name"]: tool for tool in TOOLS}
CASES = Path(__file__).with_name("eval_cases.json")
METRICS = {
    "valid_rate": "工具呼叫格式合法率",
    "tool_acc": "工具名稱正確率",
    "args_exact": "工具與參數完全相符率",
}


def score(raw, expect):
    """Only score labeled tool calls. Missing scores never enter a denominator."""
    if expect.get("should_ask_clarification"):
        return {"review": "clarification"}
    if not expect.get("tool"):
        return {"review": "unlabeled" if not expect else "no_tool"}

    scores = {"valid_rate": False, "tool_acc": False}
    if "arguments" in expect:
        scores["args_exact"] = False

    try:
        call = json.loads(raw)
    except (ValueError, TypeError):
        return scores
    if not isinstance(call, dict) or call.get("type") != "tool_call":
        return scores
    name = call.get("name")
    if not isinstance(name, str) or name not in TOOL_INDEX:
        return scores
    scores["tool_acc"] = name == expect["tool"]
    if "arguments" not in call:
        return scores
    try:
        validate(instance=call["arguments"], schema=TOOL_INDEX[name]["parameters"])
    except ValidationError:
        return scores
    scores["valid_rate"] = True
    if "arguments" in expect:
        scores["args_exact"] = scores["tool_acc"] and call["arguments"] == expect["arguments"]
    return scores


def summarize(rows):
    counts = {}
    for metric in METRICS:
        values = [row[metric] for row in rows if metric in row]
        counts[metric] = (sum(values), len(values))
    return counts


def main(call_llm=None):
    if call_llm is None:
        from common.call_llm import call_llm

    cases = json.loads(CASES.read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        messages = [{"role": "system", "content": system_prompt()}] + case["messages"]
        raw = call_llm(messages)
        result = score(raw, case["expect"])
        rows.append(result)
        if "review" in result:
            print(case["id"], result["review"], case["messages"][-1]["content"], repr(raw))
        elif not all(result.values()):
            print(case["id"], result, repr(raw))

    print(f"共 {len(rows)} 題，人工檢視 {sum('review' in row for row in rows)} 題")
    for metric, (passed, total) in summarize(rows).items():
        rate = f"{passed / total:.1%}" if total else "N/A"
        print(f"{METRICS[metric]} ({metric})  {passed}/{total}  {rate}")


if __name__ == "__main__":
    main()
