"""
Lightweight evaluation module.

Uses RAGAS to measure three key metrics:
  - faithfulness:      does the answer stay grounded in the retrieved context?
  - answer_relevancy:  is the answer relevant to the question asked?
  - context_recall:    do the retrieved chunks cover the ground-truth answer?

Usage (run a quick eval from CLI):
    python -m src.evaluation.evaluator
"""
from dataclasses import dataclass
from datasets import Dataset

from src.utils import logger


@dataclass
class EvalSample:
    question: str
    answer: str
    contexts: list[str]          # the retrieved chunk texts
    ground_truth: str = ""       # optional — needed for context_recall


@dataclass
class EvalResult:
    faithfulness: float
    answer_relevancy: float
    context_recall: float | None


def evaluate(samples: list[EvalSample]) -> list[EvalResult]:
    """
    Run RAGAS evaluation on a list of QA samples.
    Returns one EvalResult per sample.
    """
    try:
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_recall
    except ImportError:
        logger.warning("ragas not installed — skipping evaluation. pip install ragas")
        return []

    logger.info(f"Running RAGAS evaluation on {len(samples)} samples")

    data = {
        "question": [s.question for s in samples],
        "answer": [s.answer for s in samples],
        "contexts": [s.contexts for s in samples],
        "ground_truth": [s.ground_truth or s.answer for s in samples],
    }
    dataset = Dataset.from_dict(data)

    metrics = [faithfulness, answer_relevancy, context_recall]
    scores = ragas_evaluate(dataset, metrics=metrics)

    results = []
    for i in range(len(samples)):
        results.append(EvalResult(
            faithfulness=round(scores["faithfulness"][i], 3),
            answer_relevancy=round(scores["answer_relevancy"][i], 3),
            context_recall=round(scores["context_recall"][i], 3),
        ))
        logger.debug(
            f"Sample {i+1}: faithfulness={results[-1].faithfulness}, "
            f"relevancy={results[-1].answer_relevancy}, "
            f"recall={results[-1].context_recall}"
        )

    return results


def quick_eval_report(results: list[EvalResult]) -> dict:
    """Compute mean scores across all samples for a summary report."""
    if not results:
        return {}

    n = len(results)
    return {
        "num_samples": n,
        "avg_faithfulness": round(sum(r.faithfulness for r in results) / n, 3),
        "avg_answer_relevancy": round(sum(r.answer_relevancy for r in results) / n, 3),
        "avg_context_recall": round(
            sum(r.context_recall for r in results if r.context_recall is not None) / n, 3
        ),
    }
