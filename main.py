import os
from dotenv import load_dotenv

from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import PromptTemplate
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
)

load_dotenv()

##INDEXING

##fetching the transcript
video_id = "wjZofJX0v4M"
fetched = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
transcript = " ".join(snippet.text for snippet in fetched)
##print(transcript)

# --- STEP 2: Split -> Embed -> Vector Store ---
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])

embeddings = OpenAIEmbeddings(
    model="nvidia/nemotron-3.5-embed-8b:free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    check_embedding_ctx_length=False,  # Sends raw text instead of OpenAI token IDs
)

vector_store = FAISS.from_documents(chunks, embeddings)

# --- STEP 3: Retriever ---
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4},  ##gives us top 4.
)

res = retriever.invoke("What is embedding")

# --- STEP 4: Augmentation (Prompt + Query) ---
prompt = PromptTemplate(
    template="""You are a helpful assistant.
              Answer ONLY from the provided transcript context.
              If the context is insufficient, just say you don't know.
              Context:{context}
              Question: {question}""",
    input_variables=["context", "question"],
)

# --- STEP 5: Generation (Groq via init_chat_model) ---
llm = init_chat_model(
    model="openai/gpt-oss-120b",
    model_provider="groq",
    temperature=0.2,
)

parser = StrOutputParser()


def format_docs(docs):  ##integrating all the four docs into one.
    return "\n\n".join(doc.page_content for doc in docs)


# --- CONNECT EVERYTHING WITH LCEL ---
parallel_chain = RunnableParallel(
    {
        "context": retriever
        | RunnableLambda(
            format_docs
        ),  ##from retriever it goes for integration into one.
        "question": RunnablePassthrough(),
    }
)

rag_chain = parallel_chain | prompt | llm | parser

query = input()

print(rag_chain.invoke(query))
