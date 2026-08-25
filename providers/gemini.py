from google import genai
from google.genai import types

import config

from .utils import RateLimiter, with_retry

_client = None
_limiter = RateLimiter(config.GEMINI_MAX_RPM)


def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def generate(prompt: str, temperature: float = config.MAIN_TEMPERATURE, n: int = 1) -> list[str]:
    client = _get_client()
    outputs = []
    for _ in range(n):
        def _call():
            _limiter.wait()
            return client.models.generate_content(
                model=config.GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )

        response = with_retry(_call)
        outputs.append(response.text)
    return outputs
