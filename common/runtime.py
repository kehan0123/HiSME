"""Local runtime helpers for LLM calls, embeddings, and text edits."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from types import SimpleNamespace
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
        embedding_base = os.getenv("OPENAI_EMBEDDING_API_BASE")
        shared_key = default.api_key if default.api_type != "anthropic" and not embedding_base else ""
        embedding = LLMSettings(
            model=os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            base_url=embedding_base or ("" if default.api_type == "anthropic" else default.base_url),
            api_key=os.getenv("OPENAI_EMBEDDING_API_KEY", shared_key),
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
        model = os.environ.get("OPENAI_MODEL") or os.environ.get("ANTHROPIC_MODEL") or "claude-sonnet-4-6"
        is_anthropic = str(model).startswith("claude-") or "anthropic" in base_url.lower()
        api_type = os.getenv("OPENAI_API_TYPE") or ("anthropic" if is_anthropic else "openai")
        api_key = os.getenv("OPENAI_API_KEY", "")
        if api_type == "anthropic" and os.getenv("ANTHROPIC_API_KEY"):
            api_key = os.environ["ANTHROPIC_API_KEY"]
            base_url = os.getenv("ANTHROPIC_BASE_URL", "")
        max_tokens = int(os.environ.get("OPENAI_MAX_TOKENS", "4096") or "4096")
        temperature = float(os.environ.get("OPENAI_TEMPERATURE", "0.0") or "0.0")
        return LLMSettings(
            model=model,
            base_url=base_url,
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=temperature,
            api_type=api_type,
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

    def _is_anthropic(self, model: Optional[str] = None) -> bool:
        if os.getenv("OPENAI_API_TYPE"):
            return self.settings.api_type == "anthropic"
        target = str(model or self.model or "")
        return (
            target.startswith("claude-")
            or str(getattr(self.settings, "api_type", "") or "").lower() == "anthropic"
            or "anthropic" in str(getattr(self.settings, "base_url", "") or "").lower()
        )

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
        if self._is_anthropic(new_model):
            return await self._ask_anthropic_text(
                messages=messages,
                system_msgs=system_msgs,
                model=new_model or self.model,
                temperature=temperature,
            )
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
        if self._is_anthropic(new_model):
            return await self._ask_anthropic_tool(
                messages=messages,
                system_msgs=system_msgs,
                tools=tools,
                timeout=timeout,
                model=new_model or self.model,
                temperature=temperature,
            )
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

    async def _ask_anthropic_text(
        self,
        *,
        messages: List[Dict[str, Any]],
        system_msgs: Optional[List[Dict[str, Any]]],
        model: str,
        temperature: Optional[float],
    ) -> str:
        from anthropic import AsyncAnthropic

        client = self._anthropic_client()
        response = await client.messages.create(
            model=model,
            max_tokens=self.max_tokens,
            temperature=self._temperature(temperature),
            system=self._anthropic_system(system_msgs),
            messages=self._anthropic_messages(messages),
        )
        self._record_anthropic_usage(response)
        return "".join(
            str(getattr(block, "text", "") or "")
            for block in getattr(response, "content", []) or []
            if getattr(block, "type", "") == "text"
        )

    async def _ask_anthropic_tool(
        self,
        *,
        messages: List[Dict[str, Any]],
        system_msgs: Optional[List[Dict[str, Any]]],
        tools: Optional[List[Dict[str, Any]]],
        timeout: Optional[float],
        model: str,
        temperature: Optional[float],
    ) -> Any:
        client = self._anthropic_client()
        request: Dict[str, Any] = {
            "model": model,
            "max_tokens": self.max_tokens,
            "temperature": self._temperature(temperature),
            "system": self._anthropic_system(system_msgs),
            "messages": self._anthropic_messages(messages),
        }
        if tools:
            request["tools"] = [self._anthropic_tool_schema(tool) for tool in tools]
        if timeout:
            request["timeout"] = timeout
        response = await client.messages.create(**request)
        self._record_anthropic_usage(response)
        text_parts: List[str] = []
        tool_calls: List[Any] = []
        for block in getattr(response, "content", []) or []:
            btype = getattr(block, "type", "")
            if btype == "text":
                text_parts.append(str(getattr(block, "text", "") or ""))
            elif btype == "tool_use":
                tool_calls.append(
                    SimpleNamespace(
                        id=str(getattr(block, "id", "") or ""),
                        function=SimpleNamespace(
                            name=str(getattr(block, "name", "") or ""),
                            arguments=json.dumps(getattr(block, "input", {}) or {}, ensure_ascii=False),
                        ),
                    )
                )
        return SimpleNamespace(content="".join(text_parts), tool_calls=tool_calls, model_extra={})

    def _anthropic_client(self) -> Any:
        from anthropic import AsyncAnthropic

        kwargs: Dict[str, Any] = {"api_key": self.settings.api_key or os.environ.get("ANTHROPIC_API_KEY", "")}
        if self.settings.base_url:
            base_url = self.settings.base_url.rstrip("/")
            if base_url.endswith("/v1"):
                base_url = base_url[:-3]
            kwargs["base_url"] = base_url
        return AsyncAnthropic(**kwargs)

    def _anthropic_system(self, system_msgs: Optional[List[Dict[str, Any]]]) -> str:
        return "\n\n".join(str(item.get("content") or "") for item in system_msgs or [] if item.get("content"))

    def _anthropic_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        converted: List[Dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "system":
                continue
            if role == "tool":
                converted.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.get("tool_call_id", ""),
                                "content": str(msg.get("content", "")),
                            }
                        ],
                    }
                )
                continue
            if role not in {"user", "assistant"}:
                role = "user"
            content_blocks: List[Dict[str, Any]] = []
            raw_content = msg.get("content")
            if isinstance(raw_content, list):
                content_blocks.extend(raw_content)
            elif raw_content:
                content_blocks.append({"type": "text", "text": str(raw_content)})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    parsed_args = {"arguments": str(raw_args)}
                content_blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id", ""),
                        "name": fn.get("name", ""),
                        "input": parsed_args or {},
                    }
                )
            if content_blocks:
                converted.append({"role": role, "content": content_blocks})
        return self._merge_anthropic_messages(converted)

    def _merge_anthropic_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        for msg in messages:
            if merged and merged[-1].get("role") == msg.get("role"):
                merged[-1].setdefault("content", []).extend(msg.get("content", []))
            else:
                merged.append(msg)
        return merged

    def _anthropic_tool_schema(self, tool: Dict[str, Any]) -> Dict[str, Any]:
        fn = tool.get("function", tool)
        return {
            "name": fn.get("name", ""),
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
        }

    def _record_anthropic_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        self.total_input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        self.total_completion_tokens += int(getattr(usage, "output_tokens", 0) or 0)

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
    def generate_embedding(self, text: str, *, strict: bool = False) -> List[float]:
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
            if strict:
                raise
        if strict:
            raise RuntimeError("An embedding API key is required for strict retrieval")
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
