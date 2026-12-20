import streamlit as st
import pickle
import re
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Page ki setting
st.set_page_config(page_title="TruthNet - Fake News Detection", page_icon="📰", layout="centered")

MAX_LEN = 300

# Model aur Tokenizer load karna (ek hi baar load hoga, baar-baar nahi)
@st.cache_resource
def load_truthnet():
    model = load_model('truthnet_model.keras')
    with open('tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

model, tokenizer = load_truthnet()

# Wahi cleaning jo training me ki thi - ek shabd bhi alag nahi
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\(reuters\)', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_news(text):
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')
    prob = model.predict(padded, verbose=0)[0][0]  # 0 ke paas Fake, 1 ke paas Real
    return prob

# ---------- UI ----------
st.title("📰 TruthNet")
st.subheader("Fake News Detection using NLP & Deep Learning")
st.write("News ka title ya pura article neeche paste karo, model batayega ye **Real** hai ya **Fake**.")

news_text = st.text_area("News yahan paste karo:", height=200, placeholder="Yahan news likho ya paste karo...")

if st.button("Check News", type="primary"):
    if len(news_text.strip()) < 20:
        st.warning("Thodi lambi news dalo, kam se kam 20 letter. Choti headline par model sahi nahi bata payega.")
    else:
        with st.spinner("Model news padh raha hai..."):
            prob = predict_news(news_text)
        
        if prob > 0.5:
            confidence = prob * 100
            st.success(f"✅ Ye news REAL lagti hai")
            st.metric("Confidence", f"{confidence:.2f}%")
            st.progress(float(prob))
        else:
            confidence = (1 - prob) * 100
            st.error(f"🚨 Ye news FAKE lagti hai")
            st.metric("Confidence", f"{confidence:.2f}%")
            st.progress(float(1 - prob))

st.divider()
st.caption("Model: Bidirectional LSTM | Dataset: 44,898 news articles | Test Accuracy: 99.24%")