import streamlit as st 
from PIL import Image
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0
from torchvision import transforms        
import pandas as pd
import os 
from langchain_openai import ChatOpenAI

st.title("Plant (leaf) Disease Classification")

classes_list = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy']


# ── API Key ──────────────────────────────────────────────
def get_api_key():
    try:
        return st.secrets["GROQ_KEY"]
    except (KeyError, FileNotFoundError):
        key = os.environ.get("KEY")
        if not key:
            st.error("❌ GROQ API key not found. Add it to .streamlit/secrets.toml")
            st.stop()
        return key

api_key = get_api_key()

# ── Model ─────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 38)
    model.load_state_dict(torch.load("plant_model.pth", map_location="cpu"))
    model.eval()
    return model

def preprocess(image: Image.Image):
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    return val_transform(image).unsqueeze(0)

def predict(image):
    model = load_model()
    tensor = preprocess(image)
    with torch.no_grad():
        output = model(tensor)                 

    probs = torch.softmax(output, dim=1)
    top3 = torch.topk(probs, 3)

    clean_results = []
    for score, idx in zip(top3.values[0], top3.indices[0]):
        raw_name = classes_list[idx]
        name = raw_name.replace("___", " ").replace("_", " ")
        clean_results.append((name, score.item()))  # store float, not string

    return clean_results

# ── LLM ──────────────────────────────────────────────────
@st.cache_resource                             
def load_llm():
    return ChatOpenAI(
        model="llama-3.1-8b-instant",
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
    )

def build_prompt(clean_results):
    formatted = "\n".join([f"- {name} ({score*100:.1f}%)" for name, score in clean_results])
    return f"""You are an agricultural plant disease expert.

A plant disease detection model analyzed a leaf image and predicted the following possible leaf type below if it is given healthy then tell about what disease and risk it can get if it given any disease name then proceed the below instructions, explain for every item for the list:

{formatted}

Based on these predictions:

1. Explain what the disease is.
2. Describe symptoms farmers should look for.
3. Provide prevention methods.
4. Suggest treatment options.

Explain in simple language suitable for farmers."""

# ── Main UI ───────────────────────────────────────────────
uploaded_file = st.file_uploader("Upload Plant Image:", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:                 
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("🔍 Classify & Get Expert Advice"):

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Model Results")
            with st.spinner("Running model..."):
                clean_results = predict(image)

            df = pd.DataFrame(
                [(name, f"{score*100:.2f}%") for name, score in clean_results],
                columns=["Plant / Disease", "Confidence"]
            )
            st.dataframe(df, use_container_width=True)

        with col2:
            st.subheader("Confidence")
            for name, score in clean_results:   
                st.write(name)
                st.progress(score)

        st.divider()

        st.subheader("🌿 Expert Analysis")
        with st.spinner("Consulting plant disease expert..."):
            stream = load_llm().stream(build_prompt(clean_results))
            st.write_stream(stream)
