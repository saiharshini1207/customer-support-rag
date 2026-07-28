import json
from pathlib import Path

from app.evaluation.metrics import evaluate_answer
from app.schemas import QuestionRequest
from app.services.question_service import ask_question


def run_evaluation(dataset_path: Path) -> dict:
    from app.database import SessionLocal

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    results: list[dict] = []

    with SessionLocal() as db:
        for item in dataset:
            request = QuestionRequest(question=item["question"])
            response = ask_question(db=db, question=request.question)
            score = evaluate_answer(
                expected=item["expected_answer"],
                actual=response.answer,
            )
            results.append(
                {
                    "question": item["question"],
                    "expected_answer": item["expected_answer"],
                    "actual_answer": response.answer,
                    "score": score,
                }
            )

    average_score = sum(result["score"] for result in results) / len(results)
    return {
        "cases": len(results),
        "average_score": average_score,
        "results": results,
    }


if __name__ == "__main__":
    dataset_file = Path(__file__).resolve().parent / "test_dataset.json"
    summary = run_evaluation(dataset_file)
    print(json.dumps(summary, indent=2))
