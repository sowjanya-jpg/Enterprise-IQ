"""
tests/test_rag_pipeline.py
Unit and integration tests for RAGPipeline, ConversationMemory, and DocumentManager.
"""

import datetime
import tempfile
from unittest.mock import MagicMock, patch
import pytest

from backend.models.chat import ChatMessage, ChatRequest, ChatResponse
from backend.models.chunk import Chunk, RetrievedChunk
from backend.models.document import Document
from backend.services.document_manager import DocumentManager
from backend.services.memory import ConversationMemory
from backend.services.rag_pipeline import NO_CONTEXT_RESPONSE, RAGPipeline


def test_conversation_memory():
    memory = ConversationMemory()
    state = memory.get_or_create(conversation_id="conv_test_1")

    assert state.conversation_id == "conv_test_1"
    assert len(state.messages) == 0

    memory.add_message("conv_test_1", ChatMessage(role="user", content="Hello"))
    memory.add_message("conv_test_1", ChatMessage(role="assistant", content="Hi there"))

    history = memory.get_history("conv_test_1")
    assert len(history) == 2
    assert history[0].role == "user"
    assert history[1].role == "assistant"

    context_str = memory.get_context_string("conv_test_1")
    assert "User: Hello" in context_str
    assert "Assistant: Hi there" in context_str

    memory.clear("conv_test_1")
    assert len(memory.get_history("conv_test_1")) == 0


def test_document_manager_persistence():
    with tempfile.TemporaryDirectory() as tmp_dir:
        import datetime
        import os

        reg_path = os.path.join(tmp_dir, "documents.json")
        doc_mgr = DocumentManager(registry_path=reg_path)

        doc = Document(
            doc_id="doc_abc",
            filename="handbook.pdf",
            upload_time=datetime.datetime.now(datetime.timezone.utc),
            page_count=5,
            chunk_count=12,
            file_size_bytes=1024,
            status="indexed",
        )
        doc_mgr.register_document(doc)

        retrieved = doc_mgr.get_document("doc_abc")
        assert retrieved is not None
        assert retrieved.filename == "handbook.pdf"
        assert retrieved.chunk_count == 12

        # Re-initialize from same file to test persistence
        doc_mgr2 = DocumentManager(registry_path=reg_path)
        assert len(doc_mgr2.list_documents()) == 1

        deleted = doc_mgr2.delete_document("doc_abc")
        assert deleted is True
        assert len(doc_mgr2.list_documents()) == 0


def test_hallucination_control_refuses_when_no_context():
    # Mock retriever and reranker to return no candidates
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = []

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = []

    pipeline = RAGPipeline(
        retriever=mock_retriever,
        reranker=mock_reranker,
        memory=ConversationMemory(),
        document_manager=MagicMock(),
        vector_store=MagicMock(),
    )

    req = ChatRequest(question="What is the quantum encryption protocol?")
    resp = pipeline.answer_question(req)

    assert resp.retrieval_context_found is False
    assert resp.answer == NO_CONTEXT_RESPONSE
    assert len(resp.citations) == 0


@patch.object(RAGPipeline, "_call_ollama")
def test_answer_generation_and_citations(mock_call):
    mock_call.return_value = "Employees receive 20 days of paid vacation per year."

    chunk = Chunk(
        chunk_id="c_1",
        doc_id="doc_1",
        filename="leave_policy.pdf",
        page_number=3,
        text="Employees receive 20 days of paid vacation per calendar year according to section 4.",
    )
    rc = RetrievedChunk(chunk=chunk, fused_score=0.8, rerank_score=0.85)

    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [rc]

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [rc]

    pipeline = RAGPipeline(
        retriever=mock_retriever,
        reranker=mock_reranker,
        memory=ConversationMemory(),
        document_manager=MagicMock(),
        vector_store=MagicMock(),
    )

    req = ChatRequest(question="How many vacation days do employees receive?")
    resp = pipeline.answer_question(req)

    assert resp.retrieval_context_found is True
    assert "20 days" in resp.answer
    assert len(resp.citations) == 1
    assert resp.citations[0].filename == "leave_policy.pdf"
    assert resp.citations[0].page_number == 3
    assert "Employees receive 20 days" in resp.citations[0].quote


# ---------------------------------------------------------------------------
# Spec coverage: comparison mode, citation grounding, memory, prompt assembly
# ---------------------------------------------------------------------------

def _rc(doc_id, filename, page, text, score=0.9):
    chunk = Chunk(chunk_id=f"{doc_id}_p{page}", doc_id=doc_id, filename=filename,
                  page_number=page, text=text)
    return RetrievedChunk(chunk=chunk, fused_score=score, rerank_score=score)


def _doc(doc_id, filename):
    return Document(doc_id=doc_id, filename=filename,
                    upload_time=datetime.datetime.now(datetime.timezone.utc),
                    page_count=1, chunk_count=1, file_size_bytes=0, status="indexed")


def _pipeline(retriever, reranker, docs=()):
    doc_mgr = MagicMock()
    doc_mgr.list_documents.return_value = list(docs)
    return RAGPipeline(retriever=retriever, reranker=reranker,
                       memory=ConversationMemory(), document_manager=doc_mgr,
                       vector_store=MagicMock())


@patch.object(RAGPipeline, "_call_ollama")
def test_compare_mode_retrieves_from_each_document(mock_call):
    mock_call.return_value = (
        "v1 allows 10 days [Source: policy_v1.pdf, Page 2]; "
        "v2 allows 15 days [Source: policy_v2.pdf, Page 4]."
    )
    by_doc = {
        "d1": [_rc("d1", "policy_v1.pdf", 2, "Employees get 10 days of leave.")],
        "d2": [_rc("d2", "policy_v2.pdf", 4, "Employees get 15 days of leave.")],
    }
    retriever = MagicMock()
    retriever.retrieve.side_effect = lambda q, top_k, doc_ids: by_doc[doc_ids[0]]
    reranker = MagicMock()
    reranker.rerank.side_effect = lambda q, cands, top_n: cands

    pipeline = _pipeline(retriever, reranker,
                         [_doc("d1", "policy_v1.pdf"), _doc("d2", "policy_v2.pdf")])
    resp = pipeline.answer_question(ChatRequest(question="Compare leave days", mode="compare"))

    assert resp.mode == "compare"
    assert resp.retrieval_context_found is True
    searched = sorted(call.kwargs["doc_ids"][0] for call in retriever.retrieve.call_args_list)
    assert searched == ["d1", "d2"]
    assert {c.filename for c in resp.citations} == {"policy_v1.pdf", "policy_v2.pdf"}

    prompt = mock_call.call_args.args[0]
    assert "COMPARISON TASK: Compare leave days" in prompt
    assert prompt.rstrip().endswith("ANSWER:")
    assert "{context}" not in prompt and "{query}" not in prompt
    assert "DOCUMENTS IN SCOPE: policy_v1.pdf, policy_v2.pdf" in prompt


def test_compare_mode_requires_two_documents():
    retriever = MagicMock()
    pipeline = _pipeline(retriever, MagicMock(), [_doc("d1", "only.pdf")])
    resp = pipeline.answer_question(ChatRequest(question="Compare", mode="compare"))

    assert resp.retrieval_context_found is False
    assert "at least two" in resp.answer
    retriever.retrieve.assert_not_called()


@patch.object(RAGPipeline, "_call_ollama")
def test_citations_limited_to_chunks_the_answer_cites(mock_call):
    mock_call.return_value = "Remote work needs approval [Source: hr.pdf, Page 7]."
    chunks = [
        _rc("d1", "hr.pdf", 7, "Remote work requires manager approval."),
        _rc("d1", "hr.pdf", 9, "Parking is available on level 2.", score=0.5),
    ]
    retriever = MagicMock()
    retriever.retrieve.return_value = chunks
    reranker = MagicMock()
    reranker.rerank.return_value = chunks

    resp = _pipeline(retriever, reranker).answer_question(
        ChatRequest(question="What is the remote work rule?"))

    assert [c.page_number for c in resp.citations] == [7]


@patch.object(RAGPipeline, "_call_ollama")
def test_system_prompt_context_placeholder_is_filled(mock_call):
    mock_call.return_value = "Answer."
    chunks = [_rc("d1", "hr.pdf", 1, "Unique context sentence XYZ.")]
    retriever = MagicMock()
    retriever.retrieve.return_value = chunks
    reranker = MagicMock()
    reranker.rerank.return_value = chunks

    _pipeline(retriever, reranker).answer_question(ChatRequest(question="Tell me about XYZ please"))

    prompt = mock_call.call_args.args[0]
    assert "{context}" not in prompt
    assert prompt.count("Unique context sentence XYZ.") == 1


@patch.object(RAGPipeline, "_call_ollama")
def test_follow_up_question_uses_previous_question_for_retrieval(mock_call):
    mock_call.return_value = "Answer."
    chunks = [_rc("d1", "hr.pdf", 1, "Parental leave is 12 weeks.")]
    retriever = MagicMock()
    retriever.retrieve.return_value = chunks
    reranker = MagicMock()
    reranker.rerank.return_value = chunks
    pipeline = _pipeline(retriever, reranker)

    first = pipeline.answer_question(
        ChatRequest(question="How long is parental leave for new parents?"))
    pipeline.answer_question(
        ChatRequest(question="What about eligibility?", conversation_id=first.conversation_id))

    second_query = retriever.retrieve.call_args_list[-1].args[0]
    assert "parental leave" in second_query
    assert "eligibility" in second_query


@patch.object(RAGPipeline, "_call_ollama")
def test_model_refusal_returns_no_citations(mock_call):
    mock_call.return_value = "I could not find sufficient information in the uploaded documents."
    chunks = [_rc("d1", "hr.pdf", 1, "Unrelated text about parking.")]
    retriever = MagicMock()
    retriever.retrieve.return_value = chunks
    reranker = MagicMock()
    reranker.rerank.return_value = chunks

    resp = _pipeline(retriever, reranker).answer_question(ChatRequest(question="What is the bonus policy here?"))

    assert resp.retrieval_context_found is False
    assert resp.citations == []


def test_best_quote_picks_sentence_supporting_the_answer():
    text = ("Employees are expected to take a 60-minute lunch break. Team leads may approve "
            "schedule changes.\n3.1 Annual paid leave\nEligible full-time employees receive 20 days "
            "of annual paid leave per calendar year. Leave accrues monthly.")
    answer = "Employees receive 20 days of annual paid leave. [Source: hr.pdf, Page 1]"
    quote = RAGPipeline._best_quote(text, answer)
    assert "Eligible full-time employees receive 20 days" in quote
    assert "lunch" not in quote
