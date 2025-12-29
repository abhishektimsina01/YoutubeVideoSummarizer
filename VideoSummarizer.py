import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from pydantic import Field, BaseModel
from typing import Literal, Optional
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda
load_dotenv()

video_id = 'LPZh9BOjkQs'
parser = StrOutputParser()

def format_docs(retrieved_docs):
    combined_docs = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return combined_docs

try: 
    trasncript_list = YouTubeTranscriptApi().fetch(video_id, languages=['en'])
    trasncript = " ".join(chunk.text for chunk in trasncript_list)
    print(trasncript)
except Exception as e:
    print(e)

text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000 , chunk_overlap = 200)
splitted_text = text_splitter.create_documents([trasncript])
for i in splitted_text: 
    print(i.page_content)
    print("---------------------")

embedding = OllamaEmbeddings(model="llama3.2")

vector_store = FAISS.from_documents(documents=splitted_text, embedding=embedding)

retriever = vector_store.as_retriever(search_type = "similarity", search_kwargs={'k' : 4})

query = "What is Large language model"
response = retriever.invoke(query)

print(response)

llm = ChatGroq(
    model = "groq/compound-mini",
    api_key= os.getenv("api_key")
)

context = "\n\n".join(doc.page_content for doc in response)
print(context)


template = PromptTemplate(
    template="""You are a helpful assistant.
                Answer only from the provided transcript context.
                If the context is insufficient, just say you don't know.
                Question : {query}
                Context :{context}""",
    input_variables=['query', 'context']
)

prompt = template.invoke({'query' : query, 'context' : context})

# print(prompt)

# print(llm.invoke(prompt).content)   

try:
    intitalChain = RunnableParallel({
        'query' : RunnablePassthrough(),
        'context' : retriever | RunnableLambda(format_docs) 
    })

    finalChain = template | llm | parser
    combined_chain = intitalChain | finalChain
    print(combined_chain.invoke("What is large language model"))

except Exception as e:
    print(e)