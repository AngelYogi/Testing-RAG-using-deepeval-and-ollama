
import pytest



from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    GEval
)
from deepeval.test_case import SingleTurnParams
from app import chatbot, KNOWLEDGE_BASE

from deepeval.models import OllamaModel

ollama_model = OllamaModel(
    model="llama3.2:1b",
    base_url="http://localhost:11434",
    temperature=0
)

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

    actual_answer = chatbot(data["question"])

    test_case = LLMTestCase(
        input=data["question"],
        actual_output=actual_answer,
        expected_output=data["expected"],
        retrieval_context=[KNOWLEDGE_BASE]
    )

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

    assert_test(
        test_case,
        [relevancy, faithfulness, correctness]
    )
