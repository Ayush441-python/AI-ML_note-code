## Length Based
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

########################################################################################
## Text Structure Based
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
    Space exploration has led to incredible scientific discoveries.
    From landing on the Moon to exploring Mars,
    humanity continues to push the boundaries of what’s possible beyond our planet.
    These missions have not only expanded our knowledge of the universe but have also contributed to advancements in technology here on Earth.
    Satellite communications, GPS, and even certain medical imaging techniques trace their roots back to innovations driven by space programs.
"""


splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=0,
)

chunks = splitter.split_text(text)

print(len(chunks))
print(chunks)

###########################################################################################

## Markdown Based 

from langchain_text_splitters import RecursiveCharacterTextSplitter,Language

text = """
# Project Name: Smart Student Tracker

A simple Python-based project to manage and track student data, including their grades, age, and academic status.


## Features

- Add new students with relevant info
- View student details
- Check if a student is passing
- Easily extendable class-based design


## 🛠 Tech Stack

- Python 3.10+
- No external dependencies


## Getting Started

1. Clone the repo  
   ```bash
   git clone https://github.com/your-username/student-tracker.git

"""

# Initialize the splitter
splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN,
    chunk_size=200,
    chunk_overlap=0,
)

# Perform the split
chunks = splitter.split_text(text)

print(len(chunks))
print(chunks[0])