import math
import re
from dataclasses import dataclass, field
from typing import List, Optional
from .knowledge import SearchHit
from .pal_engine import PALResult


_WORD_RE = re.compile(r"[a-z0-9_]+")


@dataclass
class VerificationResult:
    verified: bool
    confidence: float
    grounding_score: float
    issues: List[str] = field(default_factory=list)


class OfflineAnswerVerifier:
    """Verifies offline PAL numeric results and RAG-grounded answers."""

    def verify_pal(self, pal_result: PALResult) -> VerificationResult:
        issues: List[str] = []
        if not pal_result.success:
            issues.append(f"PAL execution failed: {pal_result.error}")
            return VerificationResult(verified=False, confidence=0.0, grounding_score=0.0, issues=issues)

        val = pal_result.result
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            issues.append("PAL result is NaN or Inf.")
            return VerificationResult(verified=False, confidence=0.0, grounding_score=0.0, issues=issues)

        return VerificationResult(verified=True, confidence=0.99, grounding_score=1.0, issues=[])

    def verify_rag(self, answer: str, hits: List[SearchHit], min_overlap: float = 0.25) -> VerificationResult:
        issues: List[str] = []
        if not hits:
            issues.append("No local knowledge hits available to ground the answer.")
            return VerificationResult(verified=False, confidence=0.2, grounding_score=0.0, issues=issues)

        ans_tokens = set(_WORD_RE.findall(answer.lower()))
        if not ans_tokens:
            issues.append("Empty answer cannot be verified.")
            return VerificationResult(verified=False, confidence=0.0, grounding_score=0.0, issues=issues)

        corpus_tokens = set()
        for h in hits:
            corpus_tokens.update(_WORD_RE.findall(f"{h.title} {h.content}".lower()))

        overlap = len(ans_tokens & corpus_tokens) / max(1, len(ans_tokens))
        verified = overlap >= min_overlap
        if not verified:
            issues.append(f"Low grounding overlap ({overlap:.2f} < {min_overlap:.2f}).")

        confidence = min(0.98, 0.4 + 0.6 * overlap)
        return VerificationResult(
            verified=verified,
            confidence=round(confidence, 3),
            grounding_score=round(overlap, 3),
            issues=issues,
        )
