"""Compute transparent A/B CTR, ranking, lift, and significance summaries from event logs."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from scipy.stats import chi2_contingency

from .metrics import ctr, ndcg_at_k, recall_at_k


def _extract_exposed_items(event: dict[str, Any]) -> list[str]:
    items = event.get("items")
    if isinstance(items, list):
        extracted: list[str] = []
        for entry in items:
            if isinstance(entry, dict) and "item_id" in entry:
                extracted.append(str(entry["item_id"]))
            elif entry is not None:
                extracted.append(str(entry))
        return extracted
    item_id = event.get("item_id")
    if item_id is not None and str(item_id) != "":
        return [str(item_id)]
    return []


def _load_events(events: Iterable[dict[str, Any]] | Path | str) -> Iterable[dict[str, Any]]:
    if isinstance(events, (Path, str)):
        path = Path(events)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)
    else:
        for event in events:
            yield event


def evaluate_online_events(
    events: Iterable[dict[str, Any]] | Path | str,
    k: int = 10,
    alpha: float = 0.05,
) -> dict[str, Any]:
    totals: dict[str, dict[str, int]] = defaultdict(lambda: {"exposures": 0, "clicks": 0})
    seen_exposures: set[tuple[str, str]] = set()
    exposure_variant: dict[tuple[str, str], str] = {}
    clicked: set[tuple[str, str]] = set()
    exposed_slates: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    clicked_by_request: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    deferred_clicks: list[tuple[str, str, str]] = []

    for event in _load_events(events):
        if not isinstance(event, dict):
            continue
        event_type = str(event.get("event_type", ""))
        request_id = str(event.get("request_id", ""))
        variant = str(event.get("variant", ""))
        if not request_id or not variant:
            continue

        if event_type in {"exposure", "impression"}:
            for item_id in _extract_exposed_items(event):
                key = (request_id, item_id)
                if key not in seen_exposures:
                    seen_exposures.add(key)
                    exposure_variant[key] = variant
                    totals[variant]["exposures"] += 1
                    exposed_slates[variant][request_id].append(item_id)
        elif event_type == "click":
            item_id = event.get("item_id")
            if item_id is not None and str(item_id) != "":
                deferred_clicks.append((variant, request_id, str(item_id)))

    for variant, request_id, item_id in deferred_clicks:
        key = (request_id, item_id)
        if key in seen_exposures and exposure_variant.get(key) == variant and key not in clicked:
            clicked.add(key)
            totals[variant]["clicks"] += 1
            clicked_by_request[variant][request_id].add(item_id)

    summary: dict[str, Any] = {}
    all_variants = sorted(set(totals.keys()) | {"control", "treatment"})
    for variant in all_variants:
        values = totals[variant]
        reqs = exposed_slates.get(variant, {})
        if reqs:
            ndcg10 = sum(
                ndcg_at_k(slate, clicked_by_request[variant].get(req_id, set()), 10)
                for req_id, slate in reqs.items()
            ) / len(reqs)
            ndcg_k = sum(
                ndcg_at_k(slate, clicked_by_request[variant].get(req_id, set()), k)
                for req_id, slate in reqs.items()
            ) / len(reqs)
            recall_k = sum(
                recall_at_k(slate, clicked_by_request[variant].get(req_id, set()), k)
                for req_id, slate in reqs.items()
            ) / len(reqs)
        else:
            ndcg10 = 0.0
            ndcg_k = 0.0
            recall_k = 0.0

        variant_summary: dict[str, Any] = {
            "exposures": values["exposures"],
            "clicks": values["clicks"],
            "ctr": ctr(values["clicks"], values["exposures"]),
            "ndcg@10": float(ndcg10),
            f"recall@{k}": float(recall_k),
        }
        if k != 10:
            variant_summary[f"ndcg@{k}"] = float(ndcg_k)
        summary[variant] = variant_summary

    ctrl = summary["control"]
    trt = summary["treatment"]
    ctrl_ctr = float(ctrl["ctr"])
    trt_ctr = float(trt["ctr"])
    absolute_lift = float(trt_ctr - ctrl_ctr)
    relative_lift_pct = float(((trt_ctr - ctrl_ctr) / ctrl_ctr) * 100.0) if ctrl_ctr > 0.0 else 0.0

    ctrl_exp = int(ctrl["exposures"])
    ctrl_clicks = int(ctrl["clicks"])
    trt_exp = int(trt["exposures"])
    trt_clicks = int(trt["clicks"])
    ctrl_non_clicks = max(0, ctrl_exp - ctrl_clicks)
    trt_non_clicks = max(0, trt_exp - trt_clicks)

    if (
        ctrl_exp <= 0
        or trt_exp <= 0
        or (ctrl_clicks + trt_clicks) == 0
        or (ctrl_non_clicks + trt_non_clicks) == 0
    ):
        chi2_stat, p_val, significant = 0.0, 1.0, False
    else:
        chi2_raw, p_raw, _, _ = chi2_contingency(
            [[ctrl_clicks, ctrl_non_clicks], [trt_clicks, trt_non_clicks]]
        )
        chi2_stat = float(chi2_raw)
        p_val = float(p_raw)
        significant = bool(p_val < alpha)

    summary["absolute_ctr_lift"] = absolute_lift
    summary["relative_ctr_lift_pct"] = relative_lift_pct
    summary["significance"] = {
        "chi2_statistic": chi2_stat,
        "p_value": p_val,
        "significant": significant,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate online A/B test events")
    parser.add_argument("--events", type=Path, default=Path("events/online_events.jsonl"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    summary = evaluate_online_events(args.events, k=args.k, alpha=args.alpha)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
