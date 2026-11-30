from recommender.evaluation.metrics import ndcg_at_k, recall_at_k


def test_ranking_metrics():
    relevant = {"a", "c"}
    assert recall_at_k(["a", "b", "c"], relevant, 2) == 0.5
    assert ndcg_at_k(["a", "b", "c"], relevant, 3) > 0.9
