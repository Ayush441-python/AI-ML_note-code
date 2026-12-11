from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b"
)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    messages = state["messages"]

    response = llm.invoke(messages)

    return {
        "messages": [response]
    }


graph = StateGraph(ChatState)

graph.add_node("chatbot", chat_node)

graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

checkpointer = InMemorySaver()

workflow = graph.compile(
    checkpointer=checkpointer
)


config = {
    "configurable": {
        "thread_id": "user_123"
    }
}


initial_input1 = {
    "messages": [
        HumanMessage(content="Hello my name is Ayush")
    ]
}

initial_input2 = {
    "messages": [
        HumanMessage(content="What is my name?")
    ]
}


response1 = workflow.invoke(
    initial_input1,
    config=config
)

response2 = workflow.invoke(
    initial_input2,
    config=config
)

print(response1["messages"][-1].content)
print(response2["messages"][-1].content)

 


################################################################################################################
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver

from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b")

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    return {"messages": [llm.invoke(state["messages"])]}

graph = StateGraph(ChatState)
graph.add_node("chatbot", chat_node)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

DB_URI = os.getenv("DATABASE_URL")

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()
    workflow = graph.compile(checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "user_123"}}

    response = workflow.invoke(
        {"messages": [HumanMessage(content="Hello my name is Ayush")]},
        config=config
    )
    print("AI:", response["messages"][-1].content)

    response = workflow.invoke(
        {"messages": [HumanMessage(content="What is my name?")]},
        config=config
    )
    print("AI:", response["messages"][-1].content)
