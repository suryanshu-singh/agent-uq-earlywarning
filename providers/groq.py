from groq import Groq

import config

from .utils import RateLimiter, with_retry

_client = None
_limiter = RateLimiter(config.GROQ_MAX_RPM)


def _get_client():
    global _client
    if _client is None:
        _client = Groq(api_key=config.GROQ_API_KEY)
    return _client


def generate(prompt: str, temperature: float = config.MAIN_TEMPERATURE, n: int = 1) -> list[str]:
    client = _get_client()
    outputs = []
    for _ in range(n):
        def _call():
            _limiter.wait()
            return client.chat.completions.create(
                model=config.GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            )

        response = with_retry(_call)
        outputs.append(response.choices[0].message.content)
    return outputs
