import tempfile
from pathlib import Path
from src.offline_intel import (
    KnowledgeDocument,
    LocalKnowledgeEngine,
    OfflineAnswerVerifier,
    OfflineIntelligenceRouter,
    RestrictedPALEngine,
)


def test_restricted_pal_math_and_security():
    pal = RestrictedPALEngine()
    res = pal.evaluate("x = 12\ny = sqrt(144)\nx * y + 6")
    assert res.success is True
    assert res.result == 150.0

    # Security: block imports, dunders, attribute access, arbitrary calls
    for malicious in [
        "__import__('os').system('echo pwned')",
        "import os",
        "open('secret.txt', 'r')",
        "2 ** 100000",
        "1 / 0",
    ]:
        bad = pal.evaluate(malicious)
        assert bad.success is False
        assert bad.error != ""


def test_local_knowledge_bm25_vector_and_persistence():
    with tempfile.TemporaryDirectory() as tmpdir:
        idx_path = Path(tmpdir) / "kb.json"
        kb = LocalKnowledgeEngine(index_path=idx_path)
        kb.add_documents([
            KnowledgeDocument("d1", "MODE_A Policy", "Strict lossless FP16/BF16 with 100% retention."),
            KnowledgeDocument("d2", "MODE_D Policy", "Balanced Pareto-optimal Q4_K_M with 2-bit KV cache."),
        ])
        hits = kb.search("Pareto Q4_K_M", top_k=2, use_vector=True)
        assert len(hits) >= 1
        assert hits[0].doc_id == "d2"

        # Reload from disk
        kb2 = LocalKnowledgeEngine(index_path=idx_path)
        assert len(kb2.documents) == 2
        hits2 = kb2.search("lossless FP16", top_k=1)
        assert hits2[0].doc_id == "d1"


def test_offline_router_and_verifier():
    kb = LocalKnowledgeEngine()
    kb.add_documents([
        KnowledgeDocument("d1", "EdgeLLM-X", "EdgeLLM-X runs 100% offline with zero network calls."),
    ], persist=False)
    router = OfflineIntelligenceRouter(knowledge_engine=kb)

    math_resp = router.route_query("calculate sqrt(81) + 11")
    assert math_resp.offline_only is True
    assert math_resp.route == "math_pal"
    assert math_resp.pal_result == 20.0
    assert math_resp.verification.verified is True

    rag_resp = router.route_query("How does EdgeLLM-X run?")
    assert rag_resp.offline_only is True
    assert rag_resp.route == "knowledge_rag"
    assert rag_resp.verification.verified is True
