from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END, START
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage


from dotenv import load_dotenv
from typing import TypedDict, Annotated



load_dotenv()



llm = ChatGroq(
    model ="llama-3.3-70b-versatile"
)

## Buildin tool
search_tool = DuckDuckGoSearchRun()

## Custom tool
@tool
def calculator(first_num: float, second_num: float, operation: str):
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}
        
        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
    except Exception as e:
        return {"error": str(e)}



tools = [calculator,search_tool]
llm_tool = llm.bind_tools(tools)

class LLMState(TypedDict):
    message: Annotated[list[BaseMessage], add_messages]


def chat_node(state:LLMState):
    message = state['message']

    response = llm_tool.invoke(message)

    return {"messages": [response]}

tool_node = ToolNode(tools)


graph = StateGraph(LLMState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node") 

chatbot = graph.compile()

out = chatbot.invoke({"message": [HumanMessage(content="Hello!")]})

print(out["messages"])

