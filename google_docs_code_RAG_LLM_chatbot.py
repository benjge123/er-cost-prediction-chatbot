import os
import re
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

env_path = Path(r"C:\Users\思庭\Downloads\Python Projects\.env")

load_dotenv(dotenv_path=env_path)

# LLM client from Together.ai (for Mistral 7B)
from together import Together

# Load API key for Together (ensure TOGETHER_API_KEY is set in env or Streamlit secrets)
API_KEY = os.getenv("TAVILY_API_KEY", "")
client = Together(api_key=API_KEY)  # initialize the Together client with API key

# Constants / configuration
LLM_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"  # Together model endpoint for Mistral 7B Instruct&#8203;:contentReference[oaicite:3]{index=3}
NUM_RETRIEVE = 5  # number of similar records to retrieve for cost estimation

@st.cache_resource
def load_embedding_model():
    """Load the sentence transformer model for embeddings (cached to avoid reloading)."""
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return model

@st.cache_data
def load_data_and_index(data_path: str):
    df = pd.read_csv(data_path)

    # Symptom embeddings for similarity searching symptoms
    symptom_texts = df["symptoms"].astype(str).tolist()
    model = load_embedding_model()
    symptom_embeddings = model.encode(symptom_texts, show_progress_bar=False).astype('float32')

    # FAISS index for symptoms
    d = symptom_embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(symptom_embeddings)

    # ALSO EMBED DIAGNOSES FOR COST MATCHING
    unique_diagnoses = df["diagnosis"].dropna().unique().tolist()
    diagnosis_embeddings = model.encode(unique_diagnoses, show_progress_bar=False).astype('float32')

    return df, symptom_embeddings, index, unique_diagnoses, diagnosis_embeddings


# Load data and build index (execute once and cache)
DATA_CSV_PATH = r"C:\Users\思庭\Downloads\Python Projects\Rag-LLM chatbot\med_bot-main\synthetic_data\synthetic_er_data.csv"  # path to the CSV file containing ER visit records
df, embeddings, faiss_index, unique_diagnoses, diagnosis_embeddings = load_data_and_index(DATA_CSV_PATH)

print("Unique Diagnoses in Data:", unique_diagnoses[:10])  # Print first 10 diagnoses
print("Diagnosis embeddings shape:", diagnosis_embeddings.shape)


def estimate_cost_range_for_diagnosis(diagnosis: str):
    diagnosis = diagnosis.strip().lower()

    # Find records containing diagnosis keywords (case-insensitive partial match)
    matched_records = df[df["diagnosis"].str.lower().str.contains(diagnosis, na=False)]

    if matched_records.empty:
        return None  # No matching records found

    costs = matched_records["adjusted_cost"].astype(float)
    cost_min = costs.min()
    cost_max = costs.max()
    cost_avg = costs.mean()

    return {
        "min": cost_min,
        "max": cost_max,
        "average": cost_avg,
        "count": len(costs)
    }


# Initialize chat session state
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({
        "role": "assistant",
        "content": ("Hello! I am a medical cost prediction assistant. "
                    "Input your suspected diagnosis, and I'll predict possible ER costs associated with your diagnosis.")
    })

if "symptoms" not in st.session_state:
    st.session_state.symptoms = ""

# Display existing conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input for user's symptoms
user_input = st.chat_input("Enter your suspected diagnosis here...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Construct prompt clearly for Mistral
    # 1) RETRIEVAL (R in RAG): use FAISS to pull top-k similar symptom records
    embed_model = load_embedding_model()
    q_vec = embed_model.encode([user_input]).astype("float32")

    D, I = faiss_index.search(q_vec, k=5)   # I = indices of the most similar rows
    retrieved = df.iloc[I[0]][["symptoms", "diagnosis", "adjusted_cost"]]

    # Convert retrieved rows into text "context"
    context = "\n".join(
        f"- symptoms: {row.symptoms} | diagnosis: {row.diagnosis} | cost: {row.adjusted_cost}"
        for _, row in retrieved.iterrows()
    )

    # 2) AUGMENTATION (A in RAG): inject retrieved context into the LLM prompt
    prompt = f"""
    You are given similar past ER cases:

    {context}

    User input: "{user_input}"

    Pick the single most likely diagnosis for the user.
    Return ONLY the diagnosis name, and it MUST match one of the diagnoses in the cases above.
    """

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
        identified_diag = response.choices[0].message.content.strip().lower()


    except Exception as e:
        st.error(f"LLM API error: {e}")
        identified_diag = None

    if identified_diag:
        # Perform direct cost lookup
        cost_info = estimate_cost_range_for_diagnosis(identified_diag)

        if cost_info:
            assistant_reply = (
                f"The identified diagnosis is: **{identified_diag.title()}**\n\n"
                f"Estimated ER visit costs based on historical data:\n"
                f"- **Minimum Cost:** ${cost_info['min']:,.2f}\n"
                f"- **Maximum Cost:** ${cost_info['max']:,.2f}\n"
                f"- **Average Cost:** ${cost_info['average']:,.2f}\n\n"
                f"(from {cost_info['count']} past cases)"
            )
        else:
            assistant_reply = (
                f"The identified diagnosis is: **{identified_diag.title()}**, "
                "but no cost data is available in the records."
            )
    else:
        assistant_reply = "Sorry, I couldn't identify a clear diagnosis from your input. Please try again."

    # Display assistant reply
    st.session_state.messages.append({"role": "assistant", "content": assistant_reply})
    with st.chat_message("assistant"):
        st.markdown(assistant_reply)
