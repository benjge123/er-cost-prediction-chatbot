# src/model.py
import os
import pandas as pd
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline


load_dotenv()

def load_data(csv_file):
    try:
        df = pd.read_csv(csv_file)
        print(f"loaded data from {csv_file}")
        return df
    except Exception as e:
        print(f"error loading {csv_file}: {e}")
        return None


def data_clean(df):
    texts = []
    for index, row in df.iterrows():
        text = (
            f"Patient ID: {row['patient_id']}, Visit Date: {row['visit_date']}, "
            f"Symptoms: {row['symptoms']}, Symptom Category: {row['symptom_category']}, "
            f"Diagnosis: {row['diagnosis']}, Procedures: {row['procedures']}, "
            f"Severity: {row['severity']}, Insurance Type: {row['insurance_type']}, "
            f"Base Cost: ${row['base_cost']}, Adjusted Cost: ${row['adjusted_cost']}, "
            f"Zip Code: {row['zip_code']}. "
            f"This patient presented with symptoms categorized as {row['symptom_category']} and was diagnosed with {row['diagnosis']}. "
            f"The total adjusted cost was ${row['adjusted_cost']}."
        )
        texts.append(text)
    return texts



def data_block(texts, chunk_size=1000, chunk_overlap=200):
    ''' split data into blocks '''
    text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    splits = text_splitter.create_documents(texts)
    return splits

def vectorize(splits, vec_dir):
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        if os.path.exists(vec_dir):
            return Chroma(vec_dir=vec_dir, embedding_function=embeddings)
        vectorstore = Chroma.from_documents(
            documents=splits, 
            embedding=embeddings,
            vec_dir=vec_dir
        )
        
        vectorstore.persist()
            
        return vectorstore
    except Exception as e:
        print(f"error creating vector store: {e}")
        raise

def create_rag_chain(vectorstore):
    model_id = "google/flan-t5-base" # HERE IS THE MODEL USED 
    # currently using google flan, small and not insanely complex 
    # change to more robust model later
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    
    pipe = pipeline(
        "text2text-generation",
        model=model, 
        tokenizer=tokenizer, 
        max_length=512
    )
    
    llm = HuggingFacePipeline(pipeline=pipe)  
    # HERE IS PROMPT TEMPLATE - details emphasized  
    prompt_template = """Answer the following question based on the provided context:

    Context:
    {context}

    Question: {question}

    Please provide a detailed answer. If the question asks for calculations like averages, 
    counts, or percentages, make sure to calculate the exact values 
    from the information in the context.

    Answer:"""
    
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template,
    )
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm, 
        chain_type="stuff", 
        retriever=retriever, 
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    return qa_chain


def query_rag(qa_chain, query):
    try:
        result = qa_chain({"query": query})
        return {
            "question": query,
            "answer": result["result"],
            "source_documents": result["source_documents"]
        }
    except Exception as e:
        print(f"Error querying RAG system: {e}")
        return {
            "question": query,
            "answer": f"Error: {str(e)}",
            "source_documents": []
        }


def main(csv_file, query):
    vector_store_dir = "vectorstore"
    
    # need a vector storage area if not already existing
    if os.path.exists(vector_store_dir):
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        vectorstore = Chroma(vec_dir=vector_store_dir, embedding_function=embeddings)
    else:
        df = load_data(csv_file)
        
        texts = data_clean(df)
        splits = data_block(texts)
        vectorstore = vectorize(splits, vector_store_dir)
    
    qa_chain = create_rag_chain(vectorstore)
    result = query_rag(qa_chain, query)
    
    # standard print out - will make input function later to take directly from user
    print("\nQuestion:", result["question"])
    print("\nAnswer:", result["answer"])
    print("\nSource Documents:")
    for i, doc in enumerate(result["source_documents"]):
        print(f"\nDocument {i+1}:")
        print(doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content)
    
    return result

# only have 1 query rn
if __name__ == "__main__":
    csv_file = "synthetic_data/synthetic_er_data.csv"
    query = "What is the average adjusted cost for patients with abdominal pain and pancreatitis?"
    main(csv_file, query)