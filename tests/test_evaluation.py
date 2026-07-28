from pathlib import Path
from unittest.mock import MagicMock, patch

from app.evaluation.metrics import evaluate_answer
from app.evaluation.runner import run_evaluation
from app.schemas import QuestionResponse


def test_evaluate_answer_exact_match() -> None:
    score = evaluate_answer("Use reset link", "use reset link")
    assert score == 1.0


def test_evaluate_answer_partial_match() -> None:
    score = evaluate_answer("Use password reset link on login page", "Visit login page and use password reset link")
    assert score > 0.5


def test_evaluate_answer_no_match() -> None:
    score = evaluate_answer("Use reset link", "Unrelated answer")
    assert score == 0.0


@patch("app.evaluation.runner.ask_question")
def test_run_evaluation(mock_ask_question: MagicMock, tmp_path: Path) -> None:
    mock_ask_question.return_value = QuestionResponse(
        answer="Use the password reset link on the login page.",
        latency_ms=45,
        sources=[],
    )

    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text(
        '[{"question": "How do I reset my password?", "expected_answer": "Use the password reset link on the login page."}]',
        encoding="utf-8",
    )

    with patch("app.database.SessionLocal"):
        summary = run_evaluation(dataset_file)

    assert summary["cases"] == 1
    assert summary["average_score"] == 1.0
