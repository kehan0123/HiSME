"""Local runtime helpers for LLM calls, embeddings, and text edits."""
from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI


@dataclass
class LLMSettings:
    model: str
    base_url: str = ""
    api_key: str = ""
    max_tokens: int = 4096
    max_input_tokens: Optional[int] = None
    temperature: float = 0.0
    api_type: str = "openai"
    api_version: str = ""


class RuntimeConfig:
    def __init__(self) -> None:
        default = self._settings_from_env()
        embedding = LLMSettings(
            model=os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            base_url=os.environ.get("OPENAI_EMBEDDING_API_BASE", default.base_url),
            api_key=os.environ.get("OPENAI_EMBEDDING_API_KEY", default.api_key),
            max_tokens=0,
            temperature=0.0,
            api_type="openai",
        )
        self.llm: Dict[str, LLMSettings] = {
            "default": default,
            "bigmodel": default,
            "embedding": embedding,
        }

    @staticmethod
    def _settings_from_env() -> LLMSettings:
        base_url = os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL") or ""
        api_key = os.environ.get("OPENAI_API_KEY", "")
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        max_tokens = int(os.environ.get("OPENAI_MAX_TOKENS", "4096") or "4096")
        temperature = float(os.environ.get("OPENAI_TEMPERATURE", "0.0") or "0.0")
        return LLMSettings(
            model=model,
            base_url=base_url,
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=temperature,
            api_type=os.environ.get("OPENAI_API_TYPE", "openai"),
        )


config = RuntimeConfig()


class LLM:
    def __init__(self, config_name: str = "default", llm_config: Optional[Dict[str, Any]] = None) -> None:
        settings_map = llm_config or config.llm
        self.settings = settings_map.get(config_name, settings_map.get("default"))
        if self.settings is None:
            raise ValueError("No default LLM settings configured")
        self.model = self.settings.model
        self.base_url = self.settings.base_url
        self.max_tokens = int(self.settings.max_tokens or 4096)
        self.total_input_tokens = 0
        self.total_completion_tokens = 0
        kwargs: Dict[str, Any] = {"api_key": self.settings.api_key or "EMPTY"}
        if self.settings.base_url:
            kwargs["base_url"] = self.settings.base_url
        self.client = AsyncOpenAI(**kwargs)

    async def ask(
        self,
        *,
        messages: List[Dict[str, Any]],
        system_msgs: Optional[List[Dict[str, Any]]] = None,
        stream: bool = False,
        new_model: Optional[str] = None,
        temperature: Optional[float] = None,
        force_json: bool = False,
        **_: Any,
    ) -> str:
        request: Dict[str, Any] = {
            "model": new_model or self.model,
            "messages": self._messages(messages, system_msgs),
            "max_tokens": self.max_tokens,
            "temperature": self._temperature(temperature),
            "stream": stream,
        }
        if force_json:
            request["response_format"] = {"type": "json_object"}
        if stream:
            text_parts: List[str] = []
            async for event in await self.client.chat.completions.create(**request):
                choice = event.choices[0] if getattr(event, "choices", None) else None
                delta = getattr(choice, "delta", None)
                chunk = str(getattr(delta, "content", "") or "")
                if chunk:
                    text_parts.append(chunk)
            return "".join(text_parts)
        response = await self.client.chat.completions.create(**request)
        self._record_usage(response)
        choice = response.choices[0] if getattr(response, "choices", None) else None
        message = getattr(choice, "message", None)
        return str(getattr(message, "content", "") or "")

    async def ask_tool(
        self,
        *,
        messages: List[Dict[str, Any]],
        system_msgs: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        timeout: Optional[float] = None,
        new_model: Optional[str] = None,
        temperature: Optional[float] = None,
        **_: Any,
    ) -> Any:
        request: Dict[str, Any] = {
            "model": new_model or self.model,
            "messages": self._messages(messages, system_msgs),
            "max_tokens": self.max_tokens,
            "temperature": self._temperature(temperature),
        }
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        if timeout:
            request["timeout"] = timeout
        response = await self.client.chat.completions.create(**request)
        self._record_usage(response)
        choice = response.choices[0] if getattr(response, "choices", None) else None
        return getattr(choice, "message", None)

    def _messages(
        self,
        messages: List[Dict[str, Any]],
        system_msgs: Optional[List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for item in system_msgs or []:
            out.append({"role": "system", "content": str(item.get("content") or "")})
        out.extend(messages)
        return out

    def _temperature(self, override: Optional[float]) -> float:
        if override is not None:
            return float(override)
        return float(getattr(self.settings, "temperature", 0.0) or 0.0)

    def _record_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        self.total_input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        self.total_completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)


@dataclass
class EditResult:
    output: str = ""
    error: Optional[str] = None


class StrReplaceEditor:
    async def execute(self, *, action: str, content: str, old: str, new: str) -> EditResult:
        if action != "replace":
            return EditResult(error=f"unsupported action: {action}")
        if old not in content:
            return EditResult(error="old text not found")
        return EditResult(output=content.replace(old, new, 1))


class SkillRetriever:
    def generate_embedding(self, text: str) -> List[float]:
        try:
            from openai import OpenAI

            cfg = config.llm.get("embedding")
            if cfg and cfg.api_key:
                kwargs = {"api_key": cfg.api_key}
                if cfg.base_url:
                    kwargs["base_url"] = cfg.base_url
                client = OpenAI(**kwargs)
                response = client.embeddings.create(model=cfg.model, input=[text[:8000]])
                return list(response.data[0].embedding)
        except Exception:
            pass
        return _hash_embedding(text)


def _hash_embedding(text: str, dims: int = 256) -> List[float]:
    vec = [0.0] * dims
    tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dims
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]

