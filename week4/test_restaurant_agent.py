from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parent))
from restaurant_agent import build_restaurant_graph, make_initial_state


def make_mock_groq(responses: list[dict]) -> MagicMock:
    """Create a deterministic mock Groq client returning scripted JSON responses."""
    it = iter(responses)
    client = MagicMock()

    def create(**kwargs):
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = json.dumps(next(it))
        return resp

    client.chat.completions.create.side_effect = create
    return client


def test_tc1_order_retry_exhausted():
    """
    TC1:
    1. Unrelated question -> rejected without ending
    2. Partial order -> user rejects and places unavailable order
    3. Unavailable order again -> 3 order retries exhausted -> END (failed)
    """
    llm_responses = [
        {
            "intent": "unrelated",
            "dish_name": "",
            "required_quantity": "",
            "reply": "I am a restaurant food ordering agent, not a general AI agent.",
        },
        {"intent": "new_order", "dish_name": "pizza", "required_quantity": "10"},
        {"intent": "new_order", "dish_name": "tacos", "required_quantity": "2"},
        {"intent": "new_order", "dish_name": "sushi", "required_quantity": "1"},
    ]
    graph = build_restaurant_graph(
        cook_fn=lambda: True,
        server_fn=lambda: True,
        groq_client=make_mock_groq(llm_responses),
    )
    cfg = {"configurable": {"thread_id": "tc1"}}

    # Step 1: unrelated question
    state = graph.invoke(make_initial_state("What is the capital of France?"), config=cfg)
    assert "__interrupt__" in state
    assert state["status"] == "unrelated"
    assert state["order_retry_attempts"] == 3

    # Step 2: partial order (10 pizzas, 5 available)
    state = graph.invoke(Command(resume="I want 10 pizzas"), config=cfg)
    assert "__interrupt__" in state
    assert state["status"] == "awaiting_partial_confirmation"
    assert state["available_quantity"] == "5"
    assert state["order_retry_attempts"] == 2

    # Step 3: reject partial & order unavailable dish (tacos)
    state = graph.invoke(Command(resume="No, give me 2 tacos instead"), config=cfg)
    assert "__interrupt__" in state
    assert state["status"] == "awaiting_new_order"
    assert state["available_quantity"] == "0"
    assert state["order_retry_attempts"] == 1

    # Step 4: order another unavailable dish (sushi, qty 0) -> exhausted
    state = graph.invoke(Command(resume="Okay, 1 sushi"), config=cfg)
    assert "__interrupt__" not in state
    assert state["order_retry_attempts"] == 0
    assert state["status"] == "failed"
    assert state["final_result"] == "failed"
    print("TC1 PASSED:", state["messages"][-1].content)


def test_tc2_cook_and_server_retries_then_success():
    """
    TC2:
    1. Available order
    2. Cook fails once -> retries -> succeeds
    3. Server fails once -> cook retries -> succeeds -> server succeeds -> completed
    """
    llm_responses = [
        {"intent": "new_order", "dish_name": "pizza", "required_quantity": "2"},
    ]
    cook_outcomes = iter([False, True, True])
    server_outcomes = iter([False, True])

    graph = build_restaurant_graph(
        cook_fn=lambda: next(cook_outcomes),
        server_fn=lambda: next(server_outcomes),
        groq_client=make_mock_groq(llm_responses),
    )
    cfg = {"configurable": {"thread_id": "tc2"}}

    state = graph.invoke(make_initial_state("I want 2 pizzas"), config=cfg)
    assert "__interrupt__" not in state
    assert state["cook_retry_attempts"] == 1
    assert state["server_retry_attempts"] == 1
    assert state["status"] == "completed"
    assert state["final_result"] == "completed"
    print("TC2 PASSED:", state["messages"][-1].content)


def test_tc3_partial_rejected_then_retries_exhausted_on_server():
    """
    TC3:
    1. Partial order -> user rejects partial -> orders fully available dish
    2. Cook fails once -> retries -> succeeds
    3. Server fails -> cook retries -> succeeds
    4. Server fails again -> retries exhausted (no more cook retry) -> failed
    """
    llm_responses = [
        {"intent": "new_order", "dish_name": "pizza", "required_quantity": "10"},
        {"intent": "new_order", "dish_name": "burger", "required_quantity": "2"},
    ]
    cook_outcomes = iter([False, True, True])
    server_outcomes = iter([False, False])

    graph = build_restaurant_graph(
        cook_fn=lambda: next(cook_outcomes),
        server_fn=lambda: next(server_outcomes),
        groq_client=make_mock_groq(llm_responses),
    )
    cfg = {"configurable": {"thread_id": "tc3"}}

    # Step 1: partial order
    state = graph.invoke(make_initial_state("10 pizzas please"), config=cfg)
    assert "__interrupt__" in state
    assert state["status"] == "awaiting_partial_confirmation"
    assert state["order_retry_attempts"] == 2

    # Step 2: reject partial & order 2 burgers (available: 3)
    state = graph.invoke(Command(resume="No thanks, give me 2 burgers"), config=cfg)
    assert "__interrupt__" not in state
    assert state["dish_name"] == "burger"
    assert state["cook_retry_attempts"] == 1
    assert state["server_retry_attempts"] == 0
    assert state["status"] == "failed"
    assert state["final_result"] == "failed"
    print("TC3 PASSED:", state["messages"][-1].content)


if __name__ == "__main__":
    test_tc1_order_retry_exhausted()
    test_tc2_cook_and_server_retries_then_success()
    test_tc3_partial_rejected_then_retries_exhausted_on_server()
    print("\nALL TEST SCENARIOS (TC1, TC2, TC3) PASSED!")
