from __future__ import annotations

import json
import os
import random
from typing import Annotated, Callable, TypedDict

from dotenv import load_dotenv
from groq import Groq
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

load_dotenv()

DEFAULT_MODEL = "llama-3.3-70b-versatile"

# Sample menu until the exact menu is provided
DEFAULT_MENU: dict[str, int] = {
    "pizza": 5,
    "burger": 3,
    "pasta": 4,
    "salad": 2,
    "sushi": 0,
}


class OrderState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    dish_name: str
    required_quantity: str
    available_quantity: str
    status: str
    order_retry_attempts: int
    cook_retry_attempts: int
    server_retry_attempts: int
    final_result: str


def default_cook_fn() -> bool:
    """60% chance of cooking success, 40% chance of failure."""
    return random.random() < 0.6


def default_server_fn() -> bool:
    """60% chance of serving success, 40% chance of failure."""
    return random.random() < 0.6


def _extract_order_with_llm(
    client: Groq,
    model: str,
    user_text: str,
    current_status: str,
    dish_name: str,
    available_quantity: str,
    menu: dict[str, int],
) -> dict:
    """Use the LLM to classify user intent and extract dish_name and required_quantity."""
    menu_str = ", ".join(menu.keys())
    system_prompt = (
        "You are a restaurant food ordering assistant. Your ONLY job is to take a food order "
        "(a single dish name and a positive integer quantity) or handle confirmation of a partial order.\n"
        f"Current order status: '{current_status}'.\n"
        f"Previous dish: '{dish_name}', available quantity: '{available_quantity}'.\n"
        f"Known menu items (for name normalization): {menu_str}.\n\n"
        "Respond strictly in JSON with keys:\n"
        '- "intent": one of "new_order", "confirm_partial", "unrelated"\n'
        '- "dish_name": lowercase dish name string (or "" if unrelated/confirm_partial)\n'
        '- "required_quantity": positive integer as a string (e.g. "2"), or "" if not provided/unrelated\n'
        '- "reply": short message to the user if intent is "unrelated" or quantity is missing/invalid\n\n'
        "Rules:\n"
        "1. If the user message is NOT about ordering food (e.g. general questions, coding, weather, math, chitchat), "
        'set intent="unrelated" and explain that you are a food ordering agent, not a general AI agent.\n'
        '2. If current_status is "awaiting_partial_confirmation" and the user agrees to proceed with the available quantity '
        '(e.g., "yes", "ok", "go ahead", "sure", "give me that"), set intent="confirm_partial".\n'
        "3. Otherwise, if the user is ordering a dish, set intent='new_order', normalize dish_name to lowercase, "
        "and extract required_quantity as a string. If quantity is not mentioned, set required_quantity='1'."
    )

    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
    )
    content = response.choices[0].message.content or "{}"
    return json.loads(content)


def build_restaurant_graph(
    menu: dict[str, int] | None = None,
    cook_fn: Callable[[], bool] | None = None,
    server_fn: Callable[[], bool] | None = None,
    model: str = DEFAULT_MODEL,
    groq_client: Groq | None = None,
):
    """Build and compile the LangGraph restaurant order management system."""
    active_menu = {k.lower(): v for k, v in (menu or DEFAULT_MENU).items()}
    active_cook_fn = cook_fn or default_cook_fn
    active_server_fn = server_fn or default_server_fn
    client = groq_client or Groq(api_key=os.getenv("GROQ_API_KEY"))

    def llm_node(state: OrderState) -> dict:
        status = state.get("status", "")

        # 1. Server succeeded -> complete order
        if status == "served":
            msg = (
                f"Your order of {state['required_quantity']}x {state['dish_name']} is complete! "
                "Enjoy your meal!"
            )
            return {
                "messages": [AIMessage(content=msg)],
                "status": "completed",
                "final_result": "completed",
            }

        # 2. Cook or Server exhausted retries -> apologize and fail
        if status in ("cook_failed", "server_failed"):
            reason = (
                "the kitchen could not complete your dish after retries"
                if status == "cook_failed"
                else "our serving team could not deliver your order after retries"
            )
            msg = (
                f"We sincerely apologize, but {reason}. "
                f"Your order of {state['required_quantity']}x {state['dish_name']} has failed."
            )
            return {
                "messages": [AIMessage(content=msg)],
                "status": "failed",
                "final_result": "failed",
            }

        # 3. Order confirmed by order_confirm -> send to cook
        if status == "confirmed":
            msg = (
                f"Order confirmed: {state['required_quantity']}x {state['dish_name']}. "
                "Sending your order to the kitchen now."
            )
            return {
                "messages": [AIMessage(content=msg)],
                "status": "confirmed",
            }

        # 4. Partial or not_available from order_confirm -> decrement order_retry_attempts
        if status in ("partial", "not_available"):
            remaining_retries = state["order_retry_attempts"] - 1
            if remaining_retries <= 0:
                msg = (
                    "We're sorry, you have used all 3 order attempts without a confirmed order. "
                    "Thank you for visiting—please try again later."
                )
                return {
                    "messages": [AIMessage(content=msg)],
                    "order_retry_attempts": 0,
                    "status": "failed",
                    "final_result": "failed",
                }

            if status == "partial":
                msg = (
                    f"Only {state['available_quantity']}x {state['dish_name']} available "
                    f"(you requested {state['required_quantity']}). "
                    f"Would you like to proceed with {state['available_quantity']}x {state['dish_name']} "
                    f"or place a new order? ({remaining_retries} order attempts left)"
                )
                next_status = "awaiting_partial_confirmation"
            else:
                msg = (
                    f"Sorry, {state['dish_name']} is currently not available "
                    f"(available quantity: {state['available_quantity']}). "
                    f"Please place a new order. ({remaining_retries} order attempts left)"
                )
                next_status = "awaiting_new_order"

            return {
                "messages": [AIMessage(content=msg)],
                "order_retry_attempts": remaining_retries,
                "status": next_status,
            }

        # 5. Initial or user-reply turn: parse latest HumanMessage with LLM
        last_human = ""
        for m in reversed(state.get("messages", [])):
            if isinstance(m, HumanMessage):
                last_human = str(m.content)
                break

        prev_status = state.get("status", "")
        parsed = _extract_order_with_llm(
            client=client,
            model=model,
            user_text=last_human,
            current_status=prev_status,
            dish_name=state.get("dish_name", ""),
            available_quantity=state.get("available_quantity", "0"),
            menu=active_menu,
        )

        intent = parsed.get("intent", "unrelated")

        if intent == "unrelated":
            reply = parsed.get(
                "reply",
                "I am a restaurant food ordering agent, not a general AI agent. "
                "Please tell me the dish and quantity you would like to order.",
            )
            return {
                "messages": [AIMessage(content=reply)],
                "status": "unrelated",
            }

        if intent == "confirm_partial" and prev_status == "awaiting_partial_confirmation":
            avail = state["available_quantity"]
            msg = (
                f"Got it! Confirming your partial order of {avail}x {state['dish_name']}. "
                "Sending it to the kitchen now."
            )
            return {
                "messages": [AIMessage(content=msg)],
                "required_quantity": avail,
                "status": "confirmed",
            }

        dish = str(parsed.get("dish_name", "")).strip().lower()
        qty = str(parsed.get("required_quantity", "1")).strip()
        if not qty.isdigit() or int(qty) <= 0:
            qty = "1"

        return {
            "dish_name": dish,
            "required_quantity": qty,
            "status": "order_extracted",
        }

    def user_input_node(state: OrderState) -> dict:
        prompt_text = str(state["messages"][-1].content) if state.get("messages") else "Your order:"
        user_reply = interrupt(prompt_text)
        return {"messages": [HumanMessage(content=str(user_reply))]}

    def order_confirm_node(state: OrderState) -> dict:
        dish = state["dish_name"].strip().lower()
        req_qty = int(state["required_quantity"])
        avail_qty = active_menu.get(dish, 0)

        if dish not in active_menu or avail_qty <= 0:
            return {
                "available_quantity": "0",
                "status": "not_available",
            }
        if req_qty <= avail_qty:
            return {
                "available_quantity": str(avail_qty),
                "status": "confirmed",
            }
        return {
            "available_quantity": str(avail_qty),
            "status": "partial",
        }

    def cook_node(state: OrderState) -> dict:
        if active_cook_fn():
            return {"status": "ready"}

        remaining = state["cook_retry_attempts"] - 1
        if remaining > 0:
            return {
                "cook_retry_attempts": remaining,
                "status": "cook_retry",
            }
        return {
            "cook_retry_attempts": 0,
            "status": "cook_failed",
        }

    def server_node(state: OrderState) -> dict:
        if active_server_fn():
            return {"status": "served"}

        remaining_server = state["server_retry_attempts"] - 1
        if remaining_server > 0 and state["cook_retry_attempts"] > 0:
            return {
                "server_retry_attempts": remaining_server,
                "status": "server_retry_cook",
            }
        return {
            "server_retry_attempts": max(0, remaining_server),
            "status": "server_failed",
        }

    # Routing functions
    def route_after_llm(state: OrderState) -> str:
        status = state["status"]
        if status in ("completed", "failed"):
            return END
        if status == "confirmed":
            return "cook"
        if status == "order_extracted":
            return "order_confirm"
        # "partial", "not_available", "unrelated" -> wait for user input
        return "user_input"

    def route_after_cook(state: OrderState) -> str:
        status = state["status"]
        if status == "ready":
            return "server"
        if status == "cook_retry":
            return "cook"
        return "llm"

    def route_after_server(state: OrderState) -> str:
        status = state["status"]
        if status == "served":
            return "llm"
        if status == "server_retry_cook":
            return "cook"
        return "llm"

    builder = StateGraph(OrderState)
    builder.add_node("llm", llm_node)
    builder.add_node("user_input", user_input_node)
    builder.add_node("order_confirm", order_confirm_node)
    builder.add_node("cook", cook_node)
    builder.add_node("server", server_node)

    builder.add_edge(START, "llm")
    builder.add_conditional_edges(
        "llm",
        route_after_llm,
        {
            "cook": "cook",
            "order_confirm": "order_confirm",
            "user_input": "user_input",
            END: END,
        },
    )
    builder.add_edge("user_input", "llm")
    builder.add_edge("order_confirm", "llm")
    builder.add_conditional_edges(
        "cook",
        route_after_cook,
        {
            "server": "server",
            "cook": "cook",
            "llm": "llm",
        },
    )
    builder.add_conditional_edges(
        "server",
        route_after_server,
        {
            "cook": "cook",
            "llm": "llm",
        },
    )

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


def make_initial_state(user_order: str) -> OrderState:
    return {
        "messages": [HumanMessage(content=user_order)],
        "dish_name": "",
        "required_quantity": "0",
        "available_quantity": "0",
        "status": "",
        "order_retry_attempts": 3,
        "cook_retry_attempts": 2,
        "server_retry_attempts": 2,
        "final_result": "",
    }


def run_cli():
    """Run an interactive CLI session for the restaurant order agent."""
    graph = build_restaurant_graph()
    config = {"configurable": {"thread_id": "cli-session-1"}}

    print("Welcome to the Restaurant Order Agent! (Sample menu:", ", ".join(f"{k}: {v}" for k, v in DEFAULT_MENU.items()), ")")
    first_input = input("You: ").strip()
    result = graph.invoke(make_initial_state(first_input), config=config)

    while "__interrupt__" in result:
        prompt_msg = result["__interrupt__"][0].value
        print(f"Agent: {prompt_msg}")
        user_reply = input("You: ").strip()
        result = graph.invoke(Command(resume=user_reply), config=config)

    if result.get("messages"):
        print(f"Agent: {result['messages'][-1].content}")
    print(f"\nFinal Result: {result['final_result']} (status={result['status']})")


if __name__ == "__main__":
    run_cli()
