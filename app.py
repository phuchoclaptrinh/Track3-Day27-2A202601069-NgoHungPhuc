"""Streamlit approval dashboard for the Day27 HITL LangGraph workflow."""

from __future__ import annotations

import uuid

import streamlit as st

from graph import build_graph
from models import read_audit_log


def get_graph():
    """Keep one compiled graph instance across Streamlit reruns."""
    if "graph" not in st.session_state:
        st.session_state.graph = build_graph()
    return st.session_state.graph


def get_config() -> dict:
    """Return the active LangGraph thread config."""
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"day27-{uuid.uuid4()}"
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def start_workflow(customer_id: str, reviewer_id: str) -> None:
    graph = get_graph()
    config = get_config()
    initial_state = {
        "customer_id": customer_id,
        "human_decision": None,
        "reviewer_id": reviewer_id,
    }
    result = graph.invoke(initial_state, config)
    st.session_state.last_result = result


def resume_workflow(decision: str, edited_action: str | None = None) -> None:
    graph = get_graph()
    config = get_config()
    update = {"human_decision": decision}
    if edited_action:
        update["edited_action"] = edited_action
    graph.update_state(config, update)
    st.session_state.last_result = graph.invoke(None, config)


st.set_page_config(page_title="Day27 HITL Churn Review", page_icon="✅", layout="wide")
st.title("Day27 - Human-in-the-Loop Churn Risk Review")

with st.sidebar:
    st.header("Run")
    customer_id = st.selectbox(
        "Customer",
        ["CUST001", "CUST002", "CUST003"],
        help="CUST001 is high-risk, CUST002 auto-executes, CUST003 escalates.",
    )
    reviewer_id = st.text_input("Reviewer ID", value="operator_01")

    if st.button("Start workflow", type="primary"):
        start_workflow(customer_id, reviewer_id)

    if st.button("New thread"):
        st.session_state.thread_id = f"day27-{uuid.uuid4()}"
        st.session_state.pop("last_result", None)
        st.rerun()

graph = get_graph()
config = get_config()
snapshot = graph.get_state(config)
state = snapshot.values if snapshot else {}
pending_nodes = list(snapshot.next) if snapshot and snapshot.next else []

left, right = st.columns([2, 1])

with left:
    st.subheader("Action Card")
    if not state:
        st.info("Start a workflow from the sidebar.")
    else:
        st.write(f"Customer ID: `{state.get('customer_id', '-')}`")
        st.write(f"Proposed Action: `{state.get('proposed_action', '-')}`")
        st.write(f"Confidence: `{float(state.get('confidence_score', 0.0)):.2f}`")
        st.write("Reasoning:")
        st.write(state.get("reasoning", "-"))

        if pending_nodes:
            st.warning(f"Graph interrupted before: {', '.join(pending_nodes)}")
        elif state.get("execution_result"):
            st.success(state["execution_result"])

        if "execute_high_risk_action" in pending_nodes:
            st.divider()
            st.subheader("Human Review")

            approve_col, reject_col = st.columns(2)
            with approve_col:
                if st.button("Approve", type="primary"):
                    resume_workflow("approve")
                    st.rerun()
            with reject_col:
                if st.button("Reject"):
                    resume_workflow("reject")
                    st.rerun()

            edited_action = st.text_input(
                "Edited action",
                value=state.get("proposed_action", ""),
                help="Use this when the reviewer wants to change the action before resume.",
            )
            if st.button("Edit and resume"):
                resume_workflow("edit", edited_action)
                st.rerun()

with right:
    st.subheader("Graph State")
    st.json(state)
    st.caption(f"thread_id: {st.session_state.thread_id}")

st.divider()
st.subheader("Audit Trail")
entries = read_audit_log()
if not entries:
    st.info("No audit entries yet.")
else:
    st.dataframe([entry.model_dump() for entry in entries], use_container_width=True)
