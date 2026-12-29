import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from .knowledge import LocalKnowledgeEngine, SearchHit
from .pal_engine import RestrictedPALEngine
from .verifier import OfflineAnswerVerifier, VerificationResult


_MATH_HINT_RE = re.compile(r"(\d+\s*[\+\-\*\/\^]\s*\d+|sqrt\(|sin\(|cos\(|log\(|pow\(|calculate|compute|solve)", re.I)


@dataclass
class OfflineRouteResponse:
    route: str  # "math_pal", "knowledge_rag", "hybrid_pal_rag", "direct_reasoning"
    answer: str
    offline_only: bool
    latency_ms: float
    pal_result: Optional[Any] = None
    knowledge_hits: List[SearchHit] = field(default_factory=list)
    verification: Optional[VerificationResult] = None


class OfflineIntelligenceRouter:
    """Path B Offline Modular Intelligence Router (100% local, zero network)."""

    def __init__(
        self,
        knowledge_engine: Optional[LocalKnowledgeEngine] = None,
        pal_engine: Optional[RestrictedPALEngine] = None,
        verifier: Optional[OfflineAnswerVerifier] = None,
    ):
        self.knowledge = knowledge_engine or LocalKnowledgeEngine()
        self.pal = pal_engine or RestrictedPALEngine()
        self.verifier = verifier or OfflineAnswerVerifier()

    def classify_intent(self, query: str) -> str:
        has_math = bool(_MATH_HINT_RE.search(query))
        has_docs = len(self.knowledge.documents) > 0
        if has_math and has_docs and any(w in query.lower() for w in ("doc", "policy", "mode", "according", "knowledge")):
            return "hybrid_pal_rag"
        if has_math:
            return "math_pal"
        if has_docs:
            return "knowledge_rag"
        return "direct_reasoning"

    def route_query(self, query: str, top_k: int = 3, use_vector: bool = True) -> OfflineRouteResponse:
        t0 = time.perf_counter()
        route = self.classify_intent(query)

        if route == "math_pal":
            # Extract math expression if wrapped in natural language
            expr = self._extract_math_expr(query)
            pal_res = self.pal.evaluate(expr)
            ver = self.verifier.verify_pal(pal_res)
            ans = f"Result: {pal_res.result}" if pal_res.success else f"PAL Error: {pal_res.error}"
            return OfflineRouteResponse(
                route=route,
                answer=ans,
                offline_only=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                pal_result=pal_res.result if pal_res.success else None,
                verification=ver,
            )

        if route in ("knowledge_rag", "hybrid_pal_rag"):
            hits = self.knowledge.search(query, top_k=top_k, use_vector=use_vector)
            if hits:
                top = hits[0]
                ans = f"[{top.title}] {top.content}"
            else:
                ans = "No matching local knowledge found."
            ver = self.verifier.verify_rag(ans, hits)
            return OfflineRouteResponse(
                route=route,
                answer=ans,
                offline_only=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                knowledge_hits=hits,
                verification=ver,
            )

        return OfflineRouteResponse(
            route="direct_reasoning",
            answer=f"Offline direct reasoning (no local corpus loaded): {query}",
            offline_only=True,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            verification=VerificationResult(verified=True, confidence=0.7, grounding_score=0.5),
        )

    @staticmethod
    def _extract_math_expr(query: str) -> str:
        # If query is already valid python math, return as-is; otherwise strip leading words
        cleaned = re.sub(r"^(calculate|compute|solve|what is)\s+", "", query.strip(), flags=re.I)
        cleaned = cleaned.rstrip("?.!")
        return cleaned
