"""Content-aware hybrid auto-routing between official cloud APIs and local uncensored models."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from .config import AppConfig

ContentRating = Literal["unknown", "all_ages", "mature_ecchi", "adult_r18"]
RoutingMode = Literal["auto", "local_only", "cloud_only"]


class RouteDecision(BaseModel):
    target: Literal["local", "cloud"]
    reason: str
    content_rating: ContentRating = "unknown"


_ADULT_RE = re.compile(
    r"(?:\br[\s\-]?18\b|(?<!\d)18\+|for\s+adult\s+only|\badult\b|\bnsfw\b|\bhentai\b|\bexplicit\b|成人|限制级|限制級|裏番|里番)",
    re.IGNORECASE,
)
_MATURE_RE = re.compile(
    r"(?:\becchi\b|\bbikini\b|\bunderwear\b|\bintimate\b|\bswimsuit\b|\blingerie\b|泳装|内衣|性感|親密|亲密)",
    re.IGNORECASE,
)
_REFUSAL_RE = re.compile(
    r"(content_policy_violation|safety\s*system|prohibited\s*content|moderation|blocked\s*by\s*safety|"
    r"i\s+(?:cannot|can't|am\s+unable\s+to)\s+(?:process|generate|assist|fulfill)|refusal|unsafe\s+content)",
    re.IGNORECASE,
)


def infer_content_rating(
    book_title: str = "",
    genre_and_tone: str = "",
    page_notes_text: str = "",
    *,
    has_scanned_content: bool = False,
) -> ContentRating:
    """Classify book/chapter content rating conservatively from metadata and scan notes."""
    combined = " ".join(part for part in (book_title, genre_and_tone, page_notes_text) if part)
    if _ADULT_RE.search(combined):
        return "adult_r18"
    if _MATURE_RE.search(combined):
        return "mature_ecchi"
    if has_scanned_content or combined.strip():
        return "all_ages"
    return "unknown"


def resolve_route(
    config: AppConfig,
    content_rating: ContentRating,
    *,
    purpose: Literal["vlm", "image"] = "vlm",
    force_local: bool = False,
) -> RouteDecision:
    """Resolve whether a VLM or image request should use official cloud API or local uncensored stack."""
    if force_local or config.routing_mode == "local_only":
        return RouteDecision(
            target="local",
            reason="local_only policy" if not force_local else "forced local fallback",
            content_rating=content_rating,
        )

    # Hard privacy & anti-refusal rule: adult/mature content NEVER leaves the local uncensored stack.
    if content_rating in ("adult_r18", "mature_ecchi"):
        return RouteDecision(
            target="local",
            reason=f"{content_rating} content routed locally to uncensored VLM + ComfyUI",
            content_rating=content_rating,
        )

    cloud_ready = (
        bool(config.cloud_llm_base_url.strip())
        if purpose == "vlm"
        else config.cloud_image_backend != "none"
    )
    if cloud_ready and (
        content_rating == "all_ages" or config.routing_mode == "cloud_only"
    ):
        return RouteDecision(
            target="cloud",
            reason=f"{content_rating} content routed to configured official cloud {purpose} backend",
            content_rating=content_rating,
        )

    return RouteDecision(
        target="local",
        reason=f"cloud {purpose} backend not configured; using local stack",
        content_rating=content_rating,
    )


def is_cloud_refusal_error(exc: Exception) -> bool:
    """Return True if an exception looks like a cloud safety/policy refusal."""
    msg = str(exc)
    if "403" in msg or "400" in msg:
        if _REFUSAL_RE.search(msg):
            return True
    return bool(_REFUSAL_RE.search(msg))
