"""DEPRECATED shim — moved to ``llm_sdk.adapter``.

Imports here are kept so that older callers (``skill_manager/__init__.py``,
``skill_manager/extractor.py``, ``skill_manager/minedojo_extractor.py``)
continue to work without changes. New code should import from ``llm_sdk``
directly.
"""
from __future__ import annotations

from minedojo_code.client.llm_sdk.adapter import _SimpleLLM, create_llm  # noqa: F401

__all__ = ["_SimpleLLM", "create_llm"]
