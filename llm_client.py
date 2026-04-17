"""
llm_client.py — Thin wrapper that supports both Claude and OpenAI

Swap providers by changing LLM_PROVIDER in config.py (or .env).
Both clients accept the same call signature so query.py doesn't care which is active.
"""

import os
from abc import ABC, abstractmethod

from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))



class LLMClient(ABC):
    @abstractmethod
    def complete(self, system_prompt: str, user_message: str) -> str:
        """Send a prompt and return the assistant's text response."""
        pass


class ClaudeClient(LLMClient):
    """Anthropic Claude via the official Python SDK."""

    def __init__(self, model: str = "claude-opus-4-5"):
        try:
            import anthropic
        except ImportError:
            raise ImportError("Run: pip install anthropic")

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY environment variable not set.")

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model  = model

    def complete(self, system_prompt: str, user_message: str) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        return message.content[0].text


class OpenAIClient(LLMClient):
    """OpenAI GPT via the official Python SDK."""

    def __init__(self, model: str = "gpt-4o"):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Run: pip install openai")

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY environment variable not set.")

        self.client = OpenAI(api_key=api_key)
        self.model  = model

    def complete(self, system_prompt: str, user_message: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
            max_tokens=1024,
        )
        return response.choices[0].message.content


def get_llm_client() -> LLMClient:
    """
    Factory function — reads LLM_PROVIDER from environment.
    Defaults to Claude if not set.

    Set in your shell or .env file:
        LLM_PROVIDER=claude    (uses ANTHROPIC_API_KEY)
        LLM_PROVIDER=openai    (uses OPENAI_API_KEY)
    """
    provider = os.environ.get("LLM_PROVIDER", "claude").lower()

    if provider == "claude":
        model = os.environ.get("CLAUDE_MODEL", "claude-opus-4-5")
        print(f"🤖 Using Claude ({model})")
        return ClaudeClient(model=model)

    elif provider == "openai":
        model = os.environ.get("OPENAI_MODEL", "gpt-4o")
        print(f"🤖 Using OpenAI ({model})")
        return OpenAIClient(model=model)

    else:
        raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use 'claude' or 'openai'.")
