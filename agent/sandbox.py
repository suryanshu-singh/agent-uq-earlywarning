import subprocess
import sys
import tempfile
from pathlib import Path

import config


def run_checks(candidate_code: str, checks: list[str]) -> tuple[bool, str]:
    """Runs candidate_code in an isolated subprocess and evaluates each check
    expression against it. Feedback is deliberately generic (a pass count
    only, never the check expressions or expected values) so retries require
    the agent to actually reason about the bug rather than reverse-engineer
    exact values from a leaked assertion source or traceback.

    Not hardened against adversarial code - subprocess isolation with a
    timeout is enough to contain crashes/hangs from an LLM-generated patch,
    not a real security sandbox.
    """
    script = (
        f"{candidate_code}\n\n"
        f"_checks = {checks!r}\n"
        "_passed = 0\n"
        "for _expr in _checks:\n"
        "    try:\n"
        "        if eval(_expr):\n"
        "            _passed += 1\n"
        "    except Exception:\n"
        "        pass\n"
        "print(_passed, len(_checks))\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        path = Path(f.name)

    try:
        result = subprocess.run(
            [sys.executable, str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=config.SANDBOX_TIMEOUT_SECONDS,
        )
        if result.returncode != 0:
            return False, "the code raised an error before any checks could run"
        n_passed, n_total = map(int, result.stdout.strip().split())
        return n_passed == n_total, f"{n_passed}/{n_total} checks passed"
    except subprocess.TimeoutExpired:
        return False, f"timed out after {config.SANDBOX_TIMEOUT_SECONDS}s"
    finally:
        path.unlink(missing_ok=True)
