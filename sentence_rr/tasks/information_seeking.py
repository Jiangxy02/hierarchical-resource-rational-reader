"""Reserved adapter interface for a future information-seeking task.

The current dataset has no per-word question-relevance labels.  Random
``relevance`` must not be presented as real task data, so v1 deliberately does
not implement this adapter (现有数据无逐词问题相关性标签，禁止用随机 relevance
伪装成真实任务数据).
"""

from __future__ import annotations

from typing import Any


class InformationSeekingAdapter:
    """Interface placeholder pending genuine word-level relevance labels."""

    def adapt(self, sentence: dict[str, Any], question: str) -> dict[str, Any]:
        """Adapt a sentence/question pair once supported labels exist."""

        raise NotImplementedError(
            "information seeking requires genuine per-word question relevance labels"
        )
