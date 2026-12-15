
import pytest
import csv
from datetime import datetime
from pathlib import Path

from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    GEval
)
from app import chatbot, KNOWLEDGE_BASE
from deepeval.models import OllamaModel


ollama_model = OllamaModel(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
    temperature=0 #To give deterministic, consistent, and repeatable scores rather than creative or random ones.
)

CSV_FILE = Path("evaluation_results.csv")

CSV_FIELDS = [
    "timestamp",
    "model",
    "question",
    "expected_answer",
    "actual_answer",
    "answer_relevancy_score",
    "answer_relevancy_reason",
    "faithfulness_score",
    "faithfulness_reason",
    "correctness_score",
    "correctness_reason",
    "status"
]

test_data = [
    {
        "question": "How long does a refund take?",
        "expected": "Refunds take 5-7 business days."
    },
    {
        "question": "Can I return a used product?",
        "expected": "Products must be unused and in original packaging."
    },
    {
        "question": "How long does standard delivery take?",
        "expected": "Standard delivery takes 3-5 business days."
    },
    {
        "question": "Can I cancel an order after shipping?",
        "expected": "Orders cannot be cancelled after shipping."
    },
    {
        "question": "Does the company accept cryptocurrency?",
        "expected": "The available information does not specify cryptocurrency payments."
    }
]


@pytest.mark.parametrize("data", test_data)
def test_customer_support_chatbot(data):

    # 1. Get chatbot response
    actual_answer = chatbot(data["question"])

    # 2. Create test case
    test_case = LLMTestCase(
        input=data["question"],
        actual_output=actual_answer,
        expected_output=data["expected"],
        retrieval_context=[KNOWLEDGE_BASE]
    )

    # 3. Initialize metrics
    relevancy = AnswerRelevancyMetric(
        threshold=0.7,
        model=ollama_model
    )

    faithfulness = FaithfulnessMetric(
        threshold=0.7,
        model=ollama_model
    )

    correctness = GEval(
        name="Answer Correctness",
        criteria="Evaluate whether the actual answer is factually correct and matches the expected answer.",
        evaluation_params=[
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT
        ],
        threshold=0.7,
        model=ollama_model
    )

    metrics = [relevancy, faithfulness, correctness]

    # 4. Measure each metric
    for metric in metrics:
        metric.measure(test_case)

    # 5. Determine overall test status
    status = (
        "PASSED"
        if all(metric.success for metric in metrics)
        else "FAILED"
    )

    # 6. Prepare CSV record
    result = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": "qwen2.5:7b",
        "question": data["question"],
        "expected_answer": data["expected"],
        "actual_answer": actual_answer,

        "answer_relevancy_score": relevancy.score,
        "answer_relevancy_reason": relevancy.reason,

        "faithfulness_score": faithfulness.score,
        "faithfulness_reason": faithfulness.reason,

        "correctness_score": correctness.score,
        "correctness_reason": correctness.reason,

        "status": status
    }

    # 7. Save results to CSV 
    file_exists = CSV_FILE.exists() and CSV_FILE.stat().st_size > 0

    with CSV_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)

        if not file_exists:
            writer.writeheader()

        writer.writerow(result)

    print(f"\nTest status: {status}")
    print(f"Results saved to: {CSV_FILE}")

    # 8. Fail pytest if any metric failed
    failure_details = [
        f"{metric.__class__.__name__}: "
        f"score={metric.score}, reason={metric.reason}"
        for metric in metrics
        if not metric.success
    ]

    assert status == "PASSED", "\n".join(failure_details)
