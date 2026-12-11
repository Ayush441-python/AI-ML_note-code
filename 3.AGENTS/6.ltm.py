from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.store.memory import InMemoryStore
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b"
)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


store = InMemoryStore()

user_id = "user_123"

namespace = ("user", user_id, "details")


def chat_node(state: ChatState):

    memories = store.search(namespace)

    memory_text = "\n".join(
        item.value["data"]
        for item in memories
    )

    messages = [
        {
            "role": "system",
            "content": f"""
You are a helpful AI assistant.

User's long-term memories:
{memory_text}
"""
        }
    ]

    messages.extend(state["messages"])

    response = llm.invoke(messages)

    return {
        "messages": [response]
    }


graph = StateGraph(ChatState)

graph.add_node("chatbot", chat_node)

graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

workflow = graph.compile(
    store=store
)


store.put(
    namespace,
    "memory_1",
    {
        "data": "My name is Ayush"
    }
)


initial_input1 = {
    "messages": [
        HumanMessage(content="Hello")
    ]
}

initial_input2 = {
    "messages": [
        HumanMessage(content="What is my name?")
    ]
}


response1 = workflow.invoke(
    initial_input1
)

response2 = workflow.invoke(
    initial_input2
)

print(response1["messages"][-1].content)
print(response2["messages"][-1].content)


############################################################################################################
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.store.postgres import PostgresStore
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b"
)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


user_id = "user_123"

namespace = ("user", user_id, "details")


def chat_node(state: ChatState):

    memories = store.search(namespace)

    memory_text = "\n".join(
        item.value["data"]
        for item in memories
    )

    messages = [
        {
            "role": "system",
            "content": f"""
You are a helpful AI assistant.

User's long-term memories:
{memory_text}
"""
        }
    ]

    messages.extend(state["messages"])

    response = llm.invoke(messages)

    return {
        "messages": [response]
    }


graph = StateGraph(ChatState)

graph.add_node("chatbot", chat_node)

graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)


DB_URI = os.getenv("DATABASE_URL")


with PostgresStore.from_conn_string(DB_URI) as store:

    store.setup()

    workflow = graph.compile(
        store=store
    )

    store.put(
        namespace,
        "memory_1",
        {
            "data": "My name is Ayush"
        }
    )

    response = workflow.invoke(
        {
            "messages": [
                HumanMessage(
                    content="What is my name?"
                )
            ]
        }
    )

    print(response["messages"][-1].content)