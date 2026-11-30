from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from recommender.evaluation.online import evaluate_online_events


def test_online_eval_ctr_deduplication_orphan_and_out_of_order():
    events = [
        # Out-of-order click appearing before exposure
        {"request_id": "t1", "item_id": "m1", "variant": "treatment", "event_type": "click"},
        # Orphan click (never exposed)
        {"request_id": "missing", "item_id": "m99", "variant": "treatment", "event_type": "click"},
        # Exposures + duplicate exposure
        {"request_id": "t1", "item_id": "m1", "variant": "treatment", "event_type": "exposure"},
        {"request_id": "t1", "item_id": "m1", "variant": "treatment", "event_type": "exposure"},
        {"request_id": "t1", "item_id": "m2", "variant": "treatment", "event_type": "exposure"},
        # Duplicate click on (t1, m1)
        {"request_id": "t1", "item_id": "m1", "variant": "treatment", "event_type": "click"},
        # Control exposures + 1 click at rank 2
        {"request_id": "c1", "item_id": "m1", "variant": "control", "event_type": "exposure"},
        {"request_id": "c1", "item_id": "m2", "variant": "control", "event_type": "exposure"},
        {"request_id": "c1", "item_id": "m2", "variant": "control", "event_type": "click"},
    ]

    summary = evaluate_online_events(events, k=10)
    assert summary["treatment"]["exposures"] == 2
    assert summary["treatment"]["clicks"] == 1
    assert summary["treatment"]["ctr"] == pytest.approx(0.5)
    assert summary["treatment"]["ndcg@10"] == pytest.approx(1.0)
    assert summary["treatment"]["recall@10"] == pytest.approx(1.0)

    assert summary["control"]["exposures"] == 2
    assert summary["control"]["clicks"] == 1
    assert summary["control"]["ctr"] == pytest.approx(0.5)
    # Click at rank 2 out of 2 -> DCG = 1 / log2(3), IDCG = 1 / log2(2) = 1.0
    assert summary["control"]["ndcg@10"] == pytest.approx(0.63092975, abs=1e-5)
    assert summary["control"]["recall@10"] == pytest.approx(1.0)


def test_online_eval_batch_items_impression_and_blank_lines(tmp_path: Path):
    log_path = tmp_path / "events.jsonl"
    lines = [
        "",
        json.dumps({"request_id": "r_ctrl", "variant": "control", "event_type": "impression", "items": ["10", "20", "30"]}),
        json.dumps({"request_id": "r_ctrl", "variant": "control", "event_type": "click", "item_id": "20"}),
        "   ",
        json.dumps({"request_id": "r_trt", "variant": "treatment", "event_type": "impression", "items": ["40", "50", "60"]}),
        json.dumps({"request_id": "r_trt", "variant": "treatment", "event_type": "click", "item_id": "40"}),
    ]
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = evaluate_online_events(log_path, k=2)
    assert summary["control"]["exposures"] == 3
    assert summary["control"]["clicks"] == 1
    assert summary["treatment"]["exposures"] == 3
    assert summary["treatment"]["clicks"] == 1
    assert summary["control"]["recall@2"] == pytest.approx(1.0)
    assert "ndcg@2" in summary["control"]
    assert "ndcg@10" in summary["control"]


def test_online_eval_relative_lift_and_chi2_significance():
    events: list[dict] = []
    # Control: 200 exposures, 20 clicks (10% CTR)
    for i in range(200):
        events.append({"request_id": f"c_{i}", "item_id": "1", "variant": "control", "event_type": "exposure"})
        if i < 20:
            events.append({"request_id": f"c_{i}", "item_id": "1", "variant": "control", "event_type": "click"})

    # Treatment: 200 exposures, 50 clicks (25% CTR -> +150% relative lift)
    for i in range(200):
        events.append({"request_id": f"t_{i}", "item_id": "1", "variant": "treatment", "event_type": "exposure"})
        if i < 50:
            events.append({"request_id": f"t_{i}", "item_id": "1", "variant": "treatment", "event_type": "click"})

    sig_summary = evaluate_online_events(events)
    assert sig_summary["absolute_ctr_lift"] == pytest.approx(0.15)
    assert sig_summary["relative_ctr_lift_pct"] == pytest.approx(150.0)
    assert sig_summary["significance"]["chi2_statistic"] > 10.0
    assert sig_summary["significance"]["p_value"] < 0.01
    assert sig_summary["significance"]["significant"] is True

    # Zero-control / zero-margin guard
    zero_summary = evaluate_online_events([
        {"request_id": "c0", "item_id": "1", "variant": "control", "event_type": "exposure"},
        {"request_id": "t0", "item_id": "1", "variant": "treatment", "event_type": "exposure"},
    ])
    assert zero_summary["relative_ctr_lift_pct"] == 0.0
    assert zero_summary["significance"] == {"chi2_statistic": 0.0, "p_value": 1.0, "significant": False}


def test_online_eval_cli_runs_on_repo_events():
    proc = subprocess.run(
        [sys.executable, "-m", "recommender.evaluation.online", "--events", "events/online_events.jsonl"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert "control" in payload and "treatment" in payload
    assert "relative_ctr_lift_pct" in payload
    assert "significance" in payload
    assert "ndcg@10" in payload["treatment"]
    assert "recall@10" in payload["treatment"]


def test_online_eval_rejects_cross_variant_click_mismatch():
    events = [
        {"request_id": "req-x", "item_id": "10", "variant": "control", "event_type": "exposure"},
        # Malformed click claiming treatment for a control exposure
        {"request_id": "req-x", "item_id": "10", "variant": "treatment", "event_type": "click"},
    ]
    summary = evaluate_online_events(events)
    assert summary["control"]["exposures"] == 1
    assert summary["control"]["clicks"] == 0
    assert summary["treatment"]["exposures"] == 0
    assert summary["treatment"]["clicks"] == 0
