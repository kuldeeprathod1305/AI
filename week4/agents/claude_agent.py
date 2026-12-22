import ast
import json
import math
import operator
import os
from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient

# Load environment variables from .env file (GROQ_API_KEY, TAVILY_API_KEY)
load_dotenv()

# Initialize clients
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

MODEL = "openai/gpt-oss-120b"


# ---------------------------------------------------------------------------
# Tool 1: Web Search using Tavily
# ---------------------------------------------------------------------------
def web_search(query: str) -> str:
    """Search the web for a given query using Tavily and return relevant results."""
    try:
        response = tavily_client.search(query=query, max_results=5)
        results = response.get("results", [])
        if not results:
            return json.dumps({"query": query, "results": [], "message": "No results found."})

        formatted = [
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("content", ""),
            }
            for item in results
        ]
        return json.dumps({"query": query, "results": formatted})
    except Exception as exc:
        return json.dumps({"error": f"Web search failed: {exc}"})


# ---------------------------------------------------------------------------
# Tool 2: Safe Math Expression Evaluator
# ---------------------------------------------------------------------------
_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_MATH_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "pow": math.pow,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
    "factorial": math.factorial,
}

_SAFE_MATH_CONSTS = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _eval_ast_node(node: ast.AST) -> float | int:
    """Recursively evaluate a parsed math AST node safely."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_MATH_CONSTS:
        return _SAFE_MATH_CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id
        if func_name in _SAFE_MATH_FUNCS and not node.keywords:
            args = [_eval_ast_node(arg) for arg in node.args]
            return _SAFE_MATH_FUNCS[func_name](*args)
    raise ValueError(f"Unsupported expression element: {ast.dump(node)}")


def calculate_math(expression: str) -> str:
    """Evaluate a mathematical expression string (e.g., '2 * 3 + sqrt(16)') and return the result."""
    try:
        cleaned = expression.strip().replace("^", "**")
        parsed = ast.parse(cleaned, mode="eval")
        result = _eval_ast_node(parsed)
        return json.dumps({"expression": expression, "result": result})
    except Exception as exc:
        return json.dumps({"expression": expression, "error": f"Calculation failed: {exc}"})


# ---------------------------------------------------------------------------
# Tools Schema for Groq
# ---------------------------------------------------------------------------
tools = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web using Tavily for up-to-date information, news, facts, "
                "or any question that requires current external knowledge."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string to look up on the web.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_math",
            "description": (
                "Evaluate a mathematical expression and return the numerical answer. "
                "Supports +, -, *, /, //, %, **, parentheses, and common math functions "
                "like sqrt, sin, cos, tan, log, log10, exp, abs, round, factorial, pi, e."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A valid math expression string, e.g. '2 * 5 + sqrt(16)'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

AVAILABLE_TOOLS = {
    "web_search": web_search,
    "calculate_math": calculate_math,
}


# ---------------------------------------------------------------------------
# Agent Loop
# ---------------------------------------------------------------------------
def run_agent(user_input: str, max_iterations: int = 5) -> str:
    """Send user input to the Groq LLM, execute any requested tools, and return the final answer."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful AI assistant with access to two tools: "
                "web_search (for looking up information on the web) and "
                "calculate_math (for performing mathematical calculations). "
                "Use the appropriate tool when needed, or answer directly if no tool is required."
            ),
        },
        {"role": "user", "content": user_input},
    ]

    for _ in range(max_iterations):
        response = groq_client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        assistant_message = response.choices[0].message

        # If the model did not request any tool calls, return its final answer
        if not assistant_message.tool_calls:
            return assistant_message.content or ""

        # Record the assistant's tool-call request in the conversation history
        messages.append(
            {
                "role": "assistant",
                "content": assistant_message.content or "",
                "tool_calls": [tc.model_dump() for tc in assistant_message.tool_calls],
            }
        )

        # Execute each requested tool and append its output
        for tool_call in assistant_message.tool_calls:
            func_name = tool_call.function.name
            func_to_call = AVAILABLE_TOOLS.get(func_name)

            if func_to_call is None:
                tool_result = json.dumps({"error": f"Unknown tool: {func_name}"})
            else:
                try:
                    args = json.loads(tool_call.function.arguments or "{}")
                    tool_result = func_to_call(**args)
                except Exception as exc:
                    tool_result = json.dumps({"error": f"Tool execution error: {exc}"})

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": func_name,
                    "content": str(tool_result),
                }
            )

    return "Reached maximum tool iterations without a final answer."


if __name__ == "__main__":
    user_query = input("Enter your query: ")
    answer = run_agent(user_query)
    print("\nAnswer:\n", answer)
