from langgraph.graph import StateGraph,END,START
from langgraph.checkpoint.memory import InMemorySaver
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from typing import TypedDict, NotRequired


load_dotenv()
llm = ChatGroq(model="llama-3.1-8b-instant")

output = StrOutputParser()

class LLMState(TypedDict):

    topic : str
    joke : NotRequired[str]
    explaination : NotRequired[str]


def create_joke(state : LLMState) -> LLMState :
    x= state['topic']

    prompt1 = PromptTemplate.from_template(
    "You are a funny joke creator in the IT sector. "
    "Create a joke about AI, Machine Learning, or related to {topic}."
)

    chain = prompt1 | llm | output

    y = chain.invoke({"topic": x})
    return {'joke':y}



def explain_joke(state: LLMState) -> LLMState:
    x = state['joke']


    prompt2 = PromptTemplate.from_template(
    "{joke}\n\nExplain this joke."
)

    chain = prompt2 | llm | output

    z = chain.invoke({"joke": x})

    return {"explaination":z}

graph = StateGraph(LLMState)

graph.add_node('generate_joke', create_joke)
graph.add_node('explain_joke', explain_joke)


graph.add_edge(START,'generate_joke')
graph.add_edge('generate_joke','explain_joke')
graph.add_edge('explain_joke',END)

checkpointer = InMemorySaver()

workflow= graph.compile(checkpointer=checkpointer)

config1 = {"configurable": {"thread_id": "1"}}

response = workflow.invoke({"topic":"backend"},config = config1)

# print(response)
print(workflow.get_state(config1))
print(list(workflow.get_state_history(config1)))