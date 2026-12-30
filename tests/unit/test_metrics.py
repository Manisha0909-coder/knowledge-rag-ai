
import pytest

from app.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    mean_reciprocal_rank,
)


def test_precision_at_k():
    assert precision_at_k(["A", "B", "C"], {"A", "C"}, 2) == 0.5


def test_recall_at_k():
    assert recall_at_k(["A", "B", "C"], {"A", "C"}, 2) == 0.5


def test_mrr():
    assert mean_reciprocal_rank(["A", "B", "C"], {"C"}) == pytest.approx(1 / 3)


def test_precision_returns_zero_when_no_chunks_retrieved():
    assert precision_at_k([], {"A"}, 2) == 0.0


def test_recall_returns_zero_when_no_relevant_chunks():
    assert recall_at_k(["A", "B"], set(), 2) == 0.0


def test_mrr_returns_zero_when_no_relevant_chunk_found():
    assert mean_reciprocal_rank(["A", "B"], {"C"}) == 0.0


@pytest.mark.parametrize("k", [0, -1])
def test_precision_rejects_invalid_k(k):
    with pytest.raises(ValueError):
        precision_at_k(["A"], {"A"}, k)


@pytest.mark.parametrize("k", [0, -1])
def test_recall_rejects_invalid_k(k):
    with pytest.raises(ValueError):
        recall_at_k(["A"], {"A"}, k)


def test_precision_when_fewer_chunks_than_k():
    assert precision_at_k(["A"], {"A"}, 2) == 0.5
