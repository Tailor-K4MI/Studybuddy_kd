# pip install langchain-community pypdf beautifulsoup4
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from studybuddy.llm import get_llm

def load_all(doc_loc):
    return PyPDFLoader(doc_loc).load()

if __name__ == "__main__":
        
    pdf = PyPDFLoader("data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf").load()   # one Document per page
    web_docs = WebBaseLoader("https://en.wikipedia.org/wiki/Large_language_model").load()
    # print(len(pdf), pdf[0].metadata)

    prompt = ChatPromptTemplate.from_template("Summarise for a beginner in 5 bullets:\n\n{text}")
    summarise = prompt | get_llm() | StrOutputParser()

    # select 10-20 pages because the whole file(more than 100 pages) will hit the context window limit. 
    pdf_pages = pdf[14:31]

    print("\n\n-----------------------------------Web-doc Summaries--------------------------------\n\n")
    # Stuff: everything in one prompt (short text only)
    print(summarise.invoke({"text": web_docs[0].page_content[:8000]}))


    # Split into manageable chunks with slight overlap to preserve context
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    chunks = splitter.split_documents(pdf)

    # Map-reduce: summarise each page, then summarise the summaries
    # Map step: summarize each chunk independently
    chunk_summaries = [
        summarise.invoke({"text": chunk.page_content}) for chunk in chunks
    ]

    # Reduce step: combine all chunk summaries into one final summary
    final_summary = summarise.invoke({"text": "\n\n".join(chunk_summaries)})
    print("\n\n-----------------------------------Pdf Summaries--------------------------------\n\n")
    print(final_summary)