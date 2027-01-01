# pip install langchain-text-splitters langchain-huggingface numpy
# The first run downloads a small model (and PyTorch), so give it a few minutes.
# pip install langchain-chroma
import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from studybuddy.loaders import load_all

#pdf = PyPDFLoader("data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf").load()
def split_docs(pdf):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(pdf)

#print(len(chunks), "chunks. First one:", chunks[0].page_content[:200])
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")



def cosine(x, y):
    return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))


store = Chroma(
    collection_name="studybuddy",
    embedding_function=get_embeddings(),
    persist_directory="./chroma_db",       # saved to disk
)

def build_index(store, pdf):
    """Index only documents whose 'source' isn't already in the store."""
    #Document returned by your loader has doc.metadata["source"] (which PyPDFLoader and TextLoader set automatically)
    # Group docs by source file (since a PDF has multiple page Documents)
    docs_by_source = {}
    for doc in pdf:
        source = doc.metadata.get("source")
        docs_by_source.setdefault(source, []).append(doc)

    added_chunks = 0
    for source, source_docs in docs_by_source.items():
        # Ask Chroma if any chunk already exists for this specific file
        existing = store.get(where={"source": source}, limit=1)
        if not existing["ids"]:
            chunks = split_docs(source_docs)
            store.add_documents(chunks)
            added_chunks += len(chunks)

    return added_chunks




def get_retriever():
    return store.as_retriever(search_kwargs={"k": 4})
    
def get_diverse():
    return store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 20,      # candidate pool fetched before reranking (at least k)
        "lambda_mult": 0.5, # 1.0 = pure relevance, 0.0 = max diversity
    },
)
if __name__ == "__main__":
    pdf = load_all("data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf")
    chunks = split_docs(pdf)

    if not chunks:
        raise ValueError("No documents loaded from 'data'.")

    emb = get_embeddings()    

    a, b, c = emb.embed_documents(["Data extraction", "Data ingestion", "I love dogs"])    
    # To check the similarity between the topics meaning
    # print(f'''(Data extraction, Data ingestion) : {cosine(a, b)}, 
    #         (Data extraction, I love dogs) : {cosine(a, c)}, 
    #         (Data ingestion, I love dogs) : {cosine(b, c)}''')   # the first pair should score higher
    
    
    # run to store the created index of the document 
    created_chunks = build_index(store, pdf)
    #print(created_chunks)

    query = "What is data ingestion?"

    retriever = get_retriever()
    print("=== Similarity ===")
    for doc in retriever.invoke(query):
        print(doc.metadata.get("source"), "|", doc.page_content[:1200], "\n")

    diverse = get_diverse()
    print("=== MMR ===")
    for doc in diverse.invoke(query):
        print(doc.metadata.get("source"), "|", doc.page_content[:1200], "\n")