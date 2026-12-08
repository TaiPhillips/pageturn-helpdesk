"""Per-reply metrics, measured while the reply streams (plan step 6). The same code measures base, adapters and,
in Assignment 6, both engines, so the numbers can be compared.

    TTFT  = first chunk with content − request sent                         (lab cell 21: 76 ms on Qwen3-0.6B)
    ITL   = mean gap between content chunks (pieces ≠ tokens: cell 22 got 72 pieces for 73 tokens)
    tok/s = (completion_tokens − 1) / (last chunk − first chunk)            (cell 22's arithmetic)
"""

from __future__ import annotations

import time


class StreamMeter:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.first: float | None = None
        self.last: float | None = None
        self.prev: float | None = None
        self.gap_sum = 0.0
        self.gaps = 0
        self.pieces = 0

    def piece(self) -> None:
        """Call once per streamed chunk that carries content (text or a tool-call fragment)."""
        now = time.perf_counter()
        if self.first is None:
            self.first = now
        if self.prev is not None:
            self.gap_sum += now - self.prev
            self.gaps += 1
        self.prev = self.last = now
        self.pieces += 1

    def result(self, usage=None, finish_reason: str | None = None) -> dict:
        end = time.perf_counter()
        n = getattr(usage, "completion_tokens", None) if usage is not None else None
        p = getattr(usage, "prompt_tokens", None) if usage is not None else None
        details = getattr(usage, "prompt_tokens_details", None) if usage is not None else None
        cached = getattr(details, "cached_tokens", None) if details is not None else None
        decode = (self.last - self.first) if self.first is not None and self.last is not None else 0
        return {
            "ttft_ms": round((self.first - self.t0) * 1000) if self.first is not None else None,
            "itl_ms": round(1000 * self.gap_sum / self.gaps, 1) if self.gaps else None,
            "tok_s": round((n - 1) / decode, 1) if n and n > 1 and decode > 0 else None,
            "total_ms": round((end - self.t0) * 1000),
            "prompt_tokens": p, "completion_tokens": n, "cached_tokens": cached,
            "pieces": self.pieces, "finish_reason": finish_reason,
        }
