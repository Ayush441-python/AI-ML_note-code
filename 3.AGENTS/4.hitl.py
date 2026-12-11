from langchain_core.messages import BaseMessage, AIMessage
from langgraph.graph.message import add_messages
from langgraph.types import interrupt, Command

from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model = "llama-3.1-8b-instant"
)


class ChatbotState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatbotState):

    decision = interrupt({
        "type": "approval",
        "reason": "Model is about to answer this.",
        "question": state["messages"][-1].content,
        "instruction": "Approve this question? yes/no"
    })

    if decision["approved"] == "no":
        return {
            "messages": [
                AIMessage(content="Not approved.")
            ]
        }

    response = llm.invoke(state["messages"])

    return {
        "messages": [response]
    }


graph = StateGraph(ChatbotState)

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


initial_input = {
    "messages": [
        ("user", "Explain gradient descent in very simple terms.")
    ]
}


result = workflow.invoke(
    initial_input,
    config=config
)


message = result["__interrupt__"][0].value


user_input = input(
    f"\nBackend message - {message}\n"
    "Approve this question? (yes/no): "
).strip().lower()


final_result = workflow.invoke(
    Command(
        resume={
            "approved": user_input
        }
    ),
    config=config
)


print("\nFinal Response:")
print(final_result["messages"][-1].content)

