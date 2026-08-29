"""LangGraph workflow for churn-risk HITL review."""

from __future__ import annotations

from typing import Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from models import AuditEntry, append_audit_entry

AGENT_ID = "churn-risk-agent"
AUTO_REVIEWER_ID = "system_auto_execute"
DEFAULT_REVIEWER_ID = "operator_01"
LOW_RISK_CONFIDENCE_THRESHOLD = 0.85
HIGH_RISK_ACTIONS = {"increase_credit_limit"}
LOW_RISK_ACTIONS = {"send_email"}


class GraphState(TypedDict, total=False):
    """Persistent graph state carried through interrupt and resume."""

    customer_id: str
    proposed_action: str
    confidence_score: float
    reasoning: str
    human_decision: str | None
    reviewer_id: str
    edited_action: str
    execution_result: str
    route: str


CUSTOMER_FIXTURES: dict[str, dict[str, float | str]] = {
    "CUST001": {
        "total_operating_income": 32_000_000,
        "churn_probability": 0.91,
        "segment": "High churn, valuable account",
    },
    "CUST002": {
        "total_operating_income": 8_500_000,
        "churn_probability": 0.31,
        "segment": "Low churn, nurture campaign",
    },
    "CUST003": {
        "total_operating_income": 4_200_000,
        "churn_probability": 0.58,
        "segment": "Ambiguous churn signal",
    },
}


def evaluate_customer(state: GraphState) -> GraphState:
    """Evaluate customer churn risk and propose an action."""
    customer_id = state.get("customer_id", "CUST001")
    customer = CUSTOMER_FIXTURES.get(customer_id, CUSTOMER_FIXTURES["CUST001"])
    churn_probability = float(customer["churn_probability"])
    total_operating_income = float(customer["total_operating_income"])
    segment = str(customer["segment"])

    if churn_probability >= 0.75 and total_operating_income >= 20_000_000:
        proposed_action = "increase_credit_limit"
        confidence_score = 0.96
        reasoning = (
            f"{segment}. Customer has high churn probability "
            f"({churn_probability:.0%}) and strong operating income, so a "
            "credit-limit intervention may improve retention. This is a "
            "high-risk financial action and must be reviewed by a human."
        )
    elif churn_probability < 0.45:
        proposed_action = "send_email"
        confidence_score = 0.91
        reasoning = (
            f"{segment}. Customer has low churn probability "
            f"({churn_probability:.0%}), so a low-risk retention email is enough."
        )
    else:
        proposed_action = "send_email"
        confidence_score = 0.82
        reasoning = (
            f"{segment}. Churn probability is uncertain ({churn_probability:.0%}); "
            "the agent suggests an email but confidence is below the auto-execute "
            "threshold, so human review is required."
        )

    return {
        "customer_id": customer_id,
        "proposed_action": proposed_action,
        "confidence_score": confidence_score,
        "reasoning": reasoning,
        "human_decision": state.get("human_decision"),
        "reviewer_id": state.get("reviewer_id", DEFAULT_REVIEWER_ID),
    }


def route_action(state: GraphState) -> Literal["low_risk", "high_risk"]:
    """Route according to hard policy first, then confidence."""
    action = state.get("proposed_action", "")
    confidence = float(state.get("confidence_score", 0.0))

    if action in HIGH_RISK_ACTIONS:
        return "high_risk"

    if action in LOW_RISK_ACTIONS and confidence >= LOW_RISK_CONFIDENCE_THRESHOLD:
        return "low_risk"

    return "high_risk"


def execute_low_risk_action(state: GraphState) -> GraphState:
    """Automatically execute trusted low-risk actions and audit the decision."""
    action = state["proposed_action"]
    confidence = float(state["confidence_score"])

    append_audit_entry(
        AuditEntry(
            agent_id=AGENT_ID,
            action=action,
            confidence=confidence,
            reviewer_id=AUTO_REVIEWER_ID,
            decision="auto_execute",
        )
    )

    return {
        **state,
        "human_decision": "auto_execute",
        "execution_result": f"Auto-executed low-risk action: {action}",
        "route": "low_risk",
    }


def execute_high_risk_action(state: GraphState) -> GraphState:
    """Execute, abort, or edit an action after human review."""
    decision = (state.get("human_decision") or "").lower()
    reviewer_id = state.get("reviewer_id") or DEFAULT_REVIEWER_ID
    original_action = state["proposed_action"]
    edited_action = state.get("edited_action")
    final_action = edited_action if decision == "edit" and edited_action else original_action
    confidence = float(state["confidence_score"])

    if decision == "approve":
        execution_result = f"Human approved and executed action: {final_action}"
    elif decision == "reject":
        execution_result = f"Human rejected action: {original_action}. No action executed."
    elif decision == "edit":
        execution_result = f"Human edited action from {original_action} to {final_action}."
    else:
        execution_result = "High-risk action reached execution without a human decision."
        decision = "missing_decision"

    append_audit_entry(
        AuditEntry(
            agent_id=AGENT_ID,
            action=final_action,
            confidence=confidence,
            reviewer_id=reviewer_id,
            decision=decision,
        )
    )

    return {
        **state,
        "proposed_action": final_action,
        "human_decision": decision,
        "execution_result": execution_result,
        "route": "high_risk",
    }


def build_graph():
    """Build and compile the HITL graph with a MemorySaver checkpointer."""
    builder = StateGraph(GraphState)
    builder.add_node("evaluate_customer", evaluate_customer)
    builder.add_node("execute_low_risk_action", execute_low_risk_action)
    builder.add_node("execute_high_risk_action", execute_high_risk_action)

    builder.set_entry_point("evaluate_customer")
    builder.add_conditional_edges(
        "evaluate_customer",
        route_action,
        {
            "low_risk": "execute_low_risk_action",
            "high_risk": "execute_high_risk_action",
        },
    )
    builder.add_edge("execute_low_risk_action", END)
    builder.add_edge("execute_high_risk_action", END)

    memory = MemorySaver()
    return builder.compile(
        checkpointer=memory,
        interrupt_before=["execute_high_risk_action"],
    )


graph = build_graph()
