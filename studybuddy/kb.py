# pip install langchain-text-splitters langchain-huggingface numpy
# The first run downloads a small model (and PyTorch), so give it a few minutes.
import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
#from studybuddy.loaders import load_all

pdf = PyPDFLoader("data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf").load()
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(pdf)
print(len(chunks), "chunks. First one:", chunks[0].page_content[:200])

emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
a, b, c = emb.embed_documents(["Data extraction", "Data ingestion", "I love dogs"])

def cosine(x, y):
    return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))

print(f'''(Data extraction, Data ingestion) : {cosine(a, b)}, 
        (Data extraction, I love dogs) : {cosine(a, c)}, 
        (Data ingestion, I love dogs) : {cosine(b, c)}''')   # the first pair should score higher