"""Command-line checks for the Day27 HITL workflow."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

SELF_CHECK_AUDIT_PATH = Path(tempfile.gettempdir()) / "day27_self_check_audit_log.json"
os.environ["AUDIT_LOG_PATH"] = str(SELF_CHECK_AUDIT_PATH)

from graph import (
    build_graph,
    evaluate_customer,
    route_action,
)
from models import AUDIT_LOG_PATH, read_audit_log


def assert_equal(actual, expected, label: str) -> None:
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")
    print(f"OK: {label}")


def main() -> int:
    if SELF_CHECK_AUDIT_PATH.exists():
        SELF_CHECK_AUDIT_PATH.unlink()

    before_count = len(read_audit_log())

    state = evaluate_customer({"customer_id": "CUST001", "human_decision": None})
    for key in [
        "customer_id",
        "proposed_action",
        "confidence_score",
        "reasoning",
        "human_decision",
    ]:
        if key not in state:
            raise AssertionError(f"GraphState missing key: {key}")
    print("OK: GraphState contains required keys")

    confidence = float(state["confidence_score"])
    if not 0.0 <= confidence <= 1.0:
        raise AssertionError("confidence_score must be between 0.0 and 1.0")
    print("OK: confidence_score is in [0.0, 1.0]")

    assert_equal(
        route_action(
            {
                "customer_id": "TEST",
                "proposed_action": "increase_credit_limit",
                "confidence_score": 0.99,
                "reasoning": "High-risk policy override test",
                "human_decision": None,
            }
        ),
        "high_risk",
        "increase_credit_limit always routes to human review",
    )

    assert_equal(
        route_action(
            {
                "customer_id": "TEST",
                "proposed_action": "send_email",
                "confidence_score": 0.90,
                "reasoning": "Auto-execute test",
                "human_decision": None,
            }
        ),
        "low_risk",
        "send_email with confidence >= 0.85 auto-executes",
    )

    assert_equal(
        route_action(
            {
                "customer_id": "TEST",
                "proposed_action": "send_email",
                "confidence_score": 0.82,
                "reasoning": "Escalation test",
                "human_decision": None,
            }
        ),
        "high_risk",
        "send_email with confidence < 0.85 escalates",
    )

    graph = build_graph()
    high_config = {"configurable": {"thread_id": "self-check-high"}}
    graph.invoke({"customer_id": "CUST001", "human_decision": None}, high_config)
    high_snapshot = graph.get_state(high_config)
    assert_equal(
        tuple(high_snapshot.next),
        ("execute_high_risk_action",),
        "high-risk graph interrupts before execution",
    )
    if high_snapshot.values.get("customer_id") != "CUST001":
        raise AssertionError("interrupted state lost customer_id")
    print("OK: interrupted state preserves customer data")

    graph.update_state(high_config, {"human_decision": "approve", "reviewer_id": "operator_01"})
    graph.invoke(None, high_config)
    approved_state = graph.get_state(high_config).values
    assert_equal(
        approved_state.get("human_decision"),
        "approve",
        "approve resumes and executes high-risk action",
    )

    low_config = {"configurable": {"thread_id": "self-check-low"}}
    graph.invoke({"customer_id": "CUST002", "human_decision": None}, low_config)
    low_state = graph.get_state(low_config).values
    assert_equal(
        low_state.get("human_decision"),
        "auto_execute",
        "low-risk action auto-executes",
    )

    after_count = len(read_audit_log())
    if after_count < before_count + 2:
        raise AssertionError(f"audit log did not append expected entries: {AUDIT_LOG_PATH}")
    print(f"OK: audit log appended entries at {Path(AUDIT_LOG_PATH).name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
