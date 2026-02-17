import os
import streamlit as st
import pickle
import time
import langchain
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import AzureChatOpenAI
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_openai import AzureOpenAIEmbeddings, OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_community.document_loaders import UnstructuredURLLoader 
from langchain_classic.chains import RetrievalQAWithSourcesChain
from langchain_community.embeddings import HuggingFaceEmbeddings
import os

from dotenv import load_dotenv

load_dotenv()
llm = AzureChatOpenAI(
    api_key="",
    azure_endpoint="https://bks45-foundryproject-resource.cognitiveservices.azure.com/",
    api_version="2024-12-01-preview",

    azure_deployment="gpt-5.2",

    temperature=0,
    max_tokens=16384,
)
st.title("New research tool")
st.sidebar.title("Nes article urls")
urls=[]
for i in range(3):
    url=st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)


process_url_clicked=st.sidebar.button("Process URLS")
file_path="faiss_store_openai.pkl"
main_placefolder=st.empty()
if process_url_clicked:
    loader=UnstructuredURLLoader(urls=urls)
    main_placefolder.text("Loading data from URLs...")
    data=loader.load()
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000, separators=['\n\n','\n','.',','])
    main_placefolder.text("Splitting data into chunks...")

    texts=text_splitter.split_documents(data)
    #embeddings=OpenAIEmbeddings()
    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"  # Fast, good quality
    # or "sentence-transformers/all-mpnet-base-v2" for better quality
)
    vectorstore=FAISS.from_documents(texts,embeddings)
    main_placefolder.text("Saving vector store...")
    with open(file_path,"wb") as f:
        pickle.dump(vectorstore,f)


query=main_placefolder.text_input("Enter your question here")
if query:
    if os.path.exists(file_path):
        with open(file_path,"rb") as f:
            vectorstore=pickle.load(f)
            chain = RetrievalQAWithSourcesChain.from_chain_type(
                        llm=llm,                        chain_type="stuff",
                       retriever=vectorstore.as_retriever(),
                        return_source_documents=True ) )
            
            result=chain({"question":query},return_only_outputs=True)
            #{"answer": "The answer to your question.","sources": ["Source 1", "Source 2"]}
            st.header("Answer:")
            st.subheader(result["answer"])

            #Display sources
            sources = result.get("sources","")
            if sources:
                st.subheader("Sources:")
                sources_list=sources.split("\n")
                for source in sources_list:
                    st.write(source)
     

    



    
