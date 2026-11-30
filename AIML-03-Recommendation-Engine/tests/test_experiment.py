from __future__ import annotations

from recommender.service.experiment import assign_variant


def test_assignment_is_stable_and_valid():
    assert assign_variant("42") == assign_variant("42")
    assert assign_variant("42") in {"control", "treatment"}


def test_assignment_int_and_str_parity():
    for uid in [1, 7, 42, 100, 9999]:
        assert assign_variant(uid) == assign_variant(str(uid))
        assert assign_variant(uid, salt="exp_salt") == assign_variant(str(uid), salt="exp_salt")


def test_assignment_uniform_50_50_distribution():
    total = 2500
    variants = [assign_variant(f"user_{i}", salt="rec_v1") for i in range(total)]
    treatment_count = sum(1 for v in variants if v == "treatment")
    ratio = treatment_count / total
    assert 0.45 <= ratio <= 0.55, f"Unbalanced assignment ratio: {ratio:.4f}"


def test_assignment_salt_independence_and_experiment_alias():
    ids = [f"u_{i}" for i in range(500)]
    v_a = [assign_variant(uid, salt="salt_alpha") for uid in ids]
    v_b = [assign_variant(uid, salt="salt_beta") for uid in ids]
    diff_count = sum(1 for a, b in zip(v_a, v_b) if a != b)
    # Two independent 50/50 hashes should disagree on ~50% of users
    assert 180 <= diff_count <= 320
    assert assign_variant("42", experiment="custom_exp") == assign_variant("42", salt="custom_exp")
