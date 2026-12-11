from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate 
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()


prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the user queries."),
        ("human", "{input}")
    ]
)

llm = ChatGroq(model="llama-3.3-70b-versatile")

parser = StrOutputParser()

chain = prompt | llm | parser

input_text = input("Search the topic you want : ")

response = chain.invoke({"input": input_text})

print(response)