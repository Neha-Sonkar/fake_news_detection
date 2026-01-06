import streamlit as st
import numpy as np
import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import nltk

# Download NLTK stopwords if not available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Define stemming function
ps = PorterStemmer()
def stemming(content):
    if not isinstance(content, str):
        return ""
    stemmed_content = re.sub('[^a-zA-Z]', ' ', content)
    stemmed_content = stemmed_content.lower()
    stemmed_content = stemmed_content.split()
    stemmed_content = [ps.stem(word) for word in stemmed_content if word not in stopwords.words('english')]
    stemmed_content = ' '.join(stemmed_content)
    return stemmed_content

@st.cache_resource
def load_and_train_model():
    try:
        # Load data
        news_df = pd.read_csv('train.csv')
        news_df = news_df.fillna(' ')
        news_df['content'] = news_df['author'] + ' ' + news_df['title']
        
        # Apply stemming
        news_df['content'] = news_df['content'].apply(stemming)
        
        # Prepare X and y
        X = news_df['content'].values
        y = news_df['label'].values
        
        # Vectorize
        vector = TfidfVectorizer()
        X_vectorized = vector.fit_transform(X)
        
        # Split and train
        X_train, X_test, Y_train, Y_test = train_test_split(X_vectorized, y, test_size=0.2, stratify=y, random_state=2)
        model = LogisticRegression()
        model.fit(X_train, Y_train)
        
        # Optional: Evaluate accuracy
        Y_pred = model.predict(X_test)
        accuracy = accuracy_score(Y_test, Y_pred)
        st.sidebar.write(f"Model Accuracy: {accuracy:.4f}")
        
        return model, vector
    except Exception as e:
        st.error(f"Error loading or training model: {e}")
        return None, None

# Load model and vectorizer
model, vector = load_and_train_model()

# Streamlit app
st.title('Fake News Detector')

input_text = st.text_area('Enter news Article', height=200)

if st.button('Predict'):
    if input_text.strip():
        try:
            # Preprocess (stem) the input
            stemmed_input = stemming(input_text)
            
            # Transform using the fitted vectorizer
            input_data = vector.transform([stemmed_input])
            
            # Predict
            pred = model.predict(input_data)[0]
            pred_proba = model.predict_proba(input_data)[0]
            
            st.write("---")
            if pred == 1:
                st.error("The News is Fake 🚨")
                st.write(f"Confidence (Fake): {pred_proba[1]*100:.2f}%")
            else:
                st.success("The News is Real ✅")
                st.write(f"Confidence (Real): {pred_proba[0]*100:.2f}%")
            st.write("---")
        except Exception as e:
            st.error(f"Error during prediction: {e}")
    else:
        st.warning("Please enter some text to predict.")
