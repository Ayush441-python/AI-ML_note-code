### PromptTemplate → creates a text prompt with variables.
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate(
    template="Explain {topic} in simple terms.",
    input_variables=["topic"]
)

#################################################################################################
### ChatPromptTemplate → creates structured prompts for chat models using message roles.
from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate([
    ('system', 'You are a helpful {domain} expert'),
    ('human', 'Explain in simple terms, what is {topic}')
])


#################################################################################################
### Message Classes

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq

model = ChatGroq()

messages = [
    SystemMessage(content='You are a helpful assistant'),
    HumanMessage(content='Tell me about LangChain')
]

result = model.invoke(messages)

messages.append(AIMessage(content=result.content))


print(result.content)

print(messages)

#################################################################################################

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),

    MessagesPlaceholder(variable_name="history"),

    ("human", "{input}")
])

history = [
    HumanMessage(content="My name is Ayush."),
    AIMessage(content="Nice to meet you, Ayush!")
]

result = prompt.invoke({
    "history": history,
    "input": "What is my name?"
})

print(result)