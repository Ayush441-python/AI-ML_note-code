## Text Loader
from langchain_community.document_loaders import TextLoader

loader = TextLoader('cricket.txt', encoding='utf-8')

docs = loader.load()


print(docs[0])

print(type(docs))
print(len(docs))
print(docs[0].page_content)
print(docs[0].metadata)

####################################################################################

## PDF Loader
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('XYZ.pdf')

docs = loader.load()

###################################################################################

## WebBase Loader
from langchain_community.document_loaders import WebBaseLoader

url = 'https://www.connectifty.club'
loader = WebBaseLoader(url)

docs = loader.load()

###################################################################################

## CSV Laoder 
from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path='XYZ.csv')

docs = loader.load()

###################################################################################

## Directory Loader
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path='/ABC',
    glob='*.pdf',
    loader_cls=PyPDFLoader
)

docs = loader.lazy_load()

