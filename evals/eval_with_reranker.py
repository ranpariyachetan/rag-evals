
from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.test_case import LLMTestCase

import json
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric

from src.reranker import RerankingRetriever

load_dotenv()

GOLDEN_PATH = "goldens/retriever_goldens.json"
JUDGE_MODEL = "gpt-4.1-mini"
THRESHOLD = 0.7

retriver = RerankingRetriever()

with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    golden_data = json.load(f)


test_cases = []
for item in golden_data:
    
    results = retriver.invoke(item["query"])
    retrieval_context = [doc.page_content for doc in results] 
    test_case = LLMTestCase(
        input=item["query"],
        expected_output=item["ideal_answer"],
        retrieval_context=retrieval_context
    )
    test_cases.append(test_case)

metrics = [
            ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
            ContextualRecallMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True)
        ]

evaluate(
    test_cases, 
    metrics=metrics,
    hyperparameters={
        "retriever": "reranker",
        "embedding_model": "text-embedding-3-small",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "top_k": 5,
        "judge_model": JUDGE_MODEL,
        "golden_set": GOLDEN_PATH
    }
)