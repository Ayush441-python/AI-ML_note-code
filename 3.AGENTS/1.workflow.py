from langgraph.graph import StateGraph, START, END
from typing import TypedDict, NotRequired

## State
class SquareState(TypedDict):
    num: float
    sq_num: NotRequired[float]

## Node
def square(state: SquareState):
    x = state["num"]

    y = x * x

    return {"sq_num": y}

## Define Graph
graph = StateGraph(SquareState)

graph.add_node("cal_square", square)

graph.add_edge(START, "cal_square")
graph.add_edge("cal_square", END)

workflow = graph.compile()

initial_state = {
    "num": 45
}

response = workflow.invoke(initial_state)

print(response)