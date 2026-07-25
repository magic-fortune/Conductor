from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(slots=True)
class RetryConfig:
    timeout_s: float = 45.0
    max_retries: int = 2
    retry_backoff_s: float = 1.0


@dataclass(slots=True)
class LLMConfig:
    enabled: bool = True
    api_style: Literal['responses'] = 'responses'
    api_url: str = 'https://api.openai.com/v1/responses'
    api_key_env: str = 'OPENAI_API_KEY'
    model: str = 'gpt-5.2'
    temperature: float = 0.10
    max_output_tokens: int = 900
    retry: RetryConfig = field(default_factory=RetryConfig)


@dataclass(slots=True)
class ChevronArtifactPaths:
    root_dir: Path
    dataset_dir: Path
    figure_path: Path
    metadata_path: Path
