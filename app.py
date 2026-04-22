import os 
import streamlit as st
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


from dotenv import load_dotenv
load_dotenv()

os.environ["HUGGING_FACE_TOKEN"] = os.getenv("HUGGING_FACE_TOKEN")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


st.title("RAG Q&A Conversation with PDF upload including history")
st.write("Upload a PDF file and ask questions about its content. The conversation history will be maintained for a more interactive experience.")

api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(groq_api_key=api_key, model_name="llama-3.1-8b-instant")
##Chat interface
session_id = st.text_input("Session ID",value="default_session")

##Statefully manage chat history
if 'store' not in st.session_state:
    st.session_state.store = {}

uploaded_files = st.file_uploader("Upload PDF files",type='pdf',accept_multiple_files=True)

#process uploaded files and create a retriever
if uploaded_files:
    documents = []
    for uploaded_file in uploaded_files:
        temp_pdf = f"./temp.pdf"
        with open(temp_pdf, "wb") as f:
            f.write(uploaded_file.getvalue())
            file_name = uploaded_file.name
            
        loader = PyPDFLoader(temp_pdf)
        docs = loader.load()
        documents.extend(docs)
        
    
        #create retriever
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)
    vectorestore = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorestore.as_retriever()
    
    contextualize_q_system_prompt =( 
        "Given a conversation history and the latest user question"
        "which might reference context from the chat history, "
        "formulate a standalone question which can be understood"
        " without the chat history. Do NOT answer the question, "
        "just reformulate it if necessary. If the question is already standalone, return it as is."
    )
    
    contextualize_q_prompt=ChatPromptTemplate.from_messages(
        [
            (SystemMessagePromptTemplate.from_template(contextualize_q_system_prompt)),
            MessagesPlaceholder(variable_name="history"),
            (HumanMessagePromptTemplate.from_template("{input}")),
            
        ]
        )
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, prompt=contextualize_q_prompt
    )
    
    ##Answer questions 
    
    system_prompt=(
        "You are a helpful assistant for answering questions in English about the following documents: "
        "<context>{context}</context>"
        "Answer the question based on the provided context. If the answer is not contained within the context, say you don't know."
    )
    
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            (SystemMessagePromptTemplate.from_template(system_prompt)),
            MessagesPlaceholder(variable_name="history"),
            (HumanMessagePromptTemplate.from_template("{input}")),
        ]
        )
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
            
    def get_session_history(session_id: str) -> BaseChatMessageHistory:
        if session_id not in st.session_state.store:
            st.session_state.store[session_id] = StreamlitChatMessageHistory()
        return st.session_state.store[session_id]
    
    conversation_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
        output_messages_key="answer"
    )
    
    user_input = st.text_input("your question:")
    if user_input:
        session_history = get_session_history(session_id)
        
        response = conversation_rag_chain.invoke({"input": user_input}, config={"configurable": {"session_id": session_id}})
        
        st.write(st.session_state.store)
        st.write("Assistant: ", response['answer'])
        st.write("Chat History: ", session_history.messages)
