import config

from . import gemini, groq


def get_provider(name: str | None = None):
    name = name or config.PROVIDER
    if name == "gemini":
        return gemini.generate
    if name == "groq":
        return groq.generate
    raise ValueError(f"unknown provider: {name}")
