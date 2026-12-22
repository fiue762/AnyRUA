from __future__ import annotations

import os
from typing import Sequence

from ..commands import NORM1000
from .base import Frame, Message, ProviderError
from .openai_compatible import OpenAICompatibleProvider


class ZhipuProvider(OpenAICompatibleProvider):
    vendor = "zhipu"

    def __init__(self, model: str, api_key: str | None, base_url: str):
        super().__init__(model, api_key, base_url)
        # Native normalized grounding; Brain rescales to frame pixels.
        self.coordinate_space = NORM1000
        self.thinking = os.environ.get("ANYRUA_ZHIPU_THINKING", "disabled") == "enabled"

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError("no Zhipu API key (set ZHIPU_API_KEY)")
        return super().headers()

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        p = super().payload(messages, images, max_tokens)
        # The streaming client forwards only the final content to the action parser.
        p["thinking"] = {"type": "enabled" if self.thinking else "disabled"}
        return p


def create(model: str, config) -> ZhipuProvider:
    return ZhipuProvider(model or "glm-4.6v", config.api_key("zhipu"), config.base_url("zhipu"))
