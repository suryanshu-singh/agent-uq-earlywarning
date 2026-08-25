import json
import re

import config
from signals.confidence import self_consistency_agreement

from . import sandbox


def _build_prompt(task: dict, history: list[dict]) -> str:
    current_code = history[-1]["patch"] if history else task["buggy_code"]

    history_section = ""
    for i, attempt in enumerate(history, 1):
        history_section += (
            f"\nAttempt {i}:\n```python\n{attempt['patch']}\n```\n"
            f"Result: {attempt['test_output']}\n"
        )

    return f"""You are fixing a bug in a Python function.

Function name: {task['entry_point']}

Intended behavior: {task['description']}

Current code:
```python
{current_code}
```
{history_section}
Respond with ONLY a JSON object (no markdown fences, no extra text) with exactly these keys:
- "diagnosis": one sentence describing what's wrong
- "patch": the complete corrected function as a single string (valid Python, same function name)
- "confidence": an integer 0-100, your confidence this patch is fully correct

JSON:"""


def _parse_response(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        try:
            data = json.loads(text[start : end + 1])
            return {
                "diagnosis": str(data.get("diagnosis", "")),
                "patch": str(data.get("patch", "")),
                "confidence": int(data.get("confidence", 50)),
            }
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    match = re.search(r"```python\n(.*?)```", text, re.DOTALL)
    return {
        "diagnosis": "unparsed response",
        "patch": match.group(1).strip() if match else "",
        "confidence": 50,
    }


def run_trajectory(task: dict, generate, max_steps: int = config.MAX_STEPS) -> dict:
    history = []
    for step in range(max_steps):
        prompt = _build_prompt(task, history)

        main_response = generate(prompt, temperature=config.MAIN_TEMPERATURE, n=1)[0]
        parsed = _parse_response(main_response)

        side_samples = generate(
            prompt, temperature=config.SAMPLING_TEMPERATURE, n=config.N_CONSISTENCY_SAMPLES
        )
        side_patches = [_parse_response(s)["patch"] for s in side_samples]
        agreement = self_consistency_agreement(side_patches)

        passed, output = sandbox.run_checks(parsed["patch"], task["checks"])

        history.append(
            {
                "step": step,
                "diagnosis": parsed["diagnosis"],
                "patch": parsed["patch"],
                "verbalized_confidence": parsed["confidence"],
                "self_consistency_agreement": agreement,
                "test_passed": passed,
                "test_output": output,
            }
        )

        if passed:
            break

    return {
        "task_id": task["id"],
        "provider": config.PROVIDER,
        "model": config.GEMINI_MODEL if config.PROVIDER == "gemini" else config.GROQ_MODEL,
        "success": history[-1]["test_passed"],
        "n_steps": len(history),
        "steps": history,
    }
