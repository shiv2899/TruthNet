# 📰 TruthNet - Fake News Detection using NLP & Deep Learning

TruthNet is an end-to-end NLP system that classifies a news article as **Real** or **Fake** with a confidence score. It was built as my M.Tech Project-1 to study how deep learning models learn writing patterns that separate real reporting from fabricated news.

![Real News Prediction](real-news_screenshot.png)
![Fake News Prediction](fake-news_screenshot.png)

## Problem
Fake news spreads faster than verified news on social media. Manual fact-checking cannot scale, so an automated first-level filter is needed that flags suspicious articles for human review.

## Dataset
- Source: Fake and Real News Dataset (Kaggle)
- Total articles: **44,898**
- Fake: 23,481 | Real: 21,417 (balanced dataset)
- Fields used: `title` + `text` only
- `subject` and `date` were dropped intentionally, and `(Reuters)` was removed from the text to prevent **data leakage**. Without this, the model learns "Reuters = Real" instead of learning the language of news.

## Approach
1. **Text Cleaning:** lowercasing, removing URLs, HTML tags, numbers and punctuation
2. **Baseline Model:** TF-IDF (10,000 features, unigrams + bigrams) + Logistic Regression
3. **Deep Learning Model:** Tokenizer (10,000 words, max length 300) → Embedding (128-dim) → Bidirectional LSTM (64 units) → Dropout → Dense → Sigmoid
4. **Training:** 80/20 train-test split with stratification, 10% validation split, Adam optimizer, binary cross-entropy loss, Early Stopping

## Results
| Model | Accuracy | Fake news missed (False Negatives) |
|---|---|---|
| TF-IDF + Logistic Regression | 98.74% | 70 |
| **BiLSTM (TruthNet)** | **99.24%** | **23** |

The BiLSTM model was selected not only for higher accuracy, but because it reduced the most harmful error, fake news classified as real, from 70 to 23 out of 8,980 test articles.

![Training Graph](training_graph.png)
![Confusion Matrix](confusion_matrix.png)

## Tech Stack
Python, TensorFlow / Keras, Scikit-learn, Pandas, Streamlit, Google Colab

## How to Run
```bash
git clone https://github.com/shiv2899/TruthNet.git
cd TruthNet
pip install -r requirements.txt
conda activate truthnet
streamlit run app.py
```
Then open `http://localhost:8501`, paste a news article and click **Check News**.

## Project Structure
```
TruthNet/
├── app.py                    # Streamlit UI
├── TruthNet_Training.ipynb   # Full training notebook
├── truthnet_model.keras      # Trained BiLSTM model
├── tokenizer.pkl             # Fitted tokenizer
├── requirements.txt
├── training_graph.png
└── confusion_matrix.png
```

## Limitations & Future Work
- The dataset is mostly US political news from 2016-2017, so performance may drop on Indian news, other topics, or very short headlines.
- The model learns writing style, it does not verify facts against external sources.
- Future work: fine-tune DistilBERT, add Hindi news support, and add explainability to highlight words that influenced the prediction.

## Author
**Shivankush Singh** - M.Tech CSE (AI & ML)
