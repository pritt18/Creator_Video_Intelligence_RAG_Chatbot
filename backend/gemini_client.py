import os
from typing import Iterator

from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def _get_model() -> genai.GenerativeModel:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured in environment.")
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(GEMINI_MODEL_NAME)


def generate_text(prompt: str, timeout: float = 30.0) -> str:
    model = _get_model()
    response = model.generate_content(prompt, request_options={"timeout": timeout})
    return response.text or ""


def stream_text(prompt: str, timeout: float = 30.0) -> Iterator[str]:
    model = _get_model()
    response = model.generate_content(prompt, stream=True, request_options={"timeout": timeout})
    for chunk in response:
        text = getattr(chunk, "text", None)
        if text:
            yield text
