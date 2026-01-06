## 📰 Fake News Detection System
## Overview

This project is a Fake News Detection web application built using Machine Learning and Natural Language Processing (NLP).
The system classifies a news article as Real or Fake based on its textual content using a Logistic Regression model trained on labeled news data.
The application provides:
- Text preprocessing using NLP techniques.
- Machine learning-based classification.
- A user-friendly Streamlit web interface.
- Prediction confidence scores.

## Features
- Cleans and preprocesses text using stemming and stopword removal.
- Converts text into numerical features using TF-IDF.
- Trains a Logistic Regression classifier.
- Displays prediction results with confidence percentage.
- Interactive web UI built with Streamlit.

## Tech Stack
- Python
- Streamlit (Web Interface)
- Scikit-learn (Machine Learning)
- NLTK (Text Preprocessing)
- Pandas & NumPy (Data Handling)

## Machine Learning Pipeline
1️⃣ Data Preprocessing
- Removes special characters and punctuation.
- Converts text to lowercase.
- Removes stopwords using NLTK.
- Applies Porter Stemming to reduce words to their root form.

2️⃣ Feature Extraction
- Uses TF-IDF Vectorization to convert text into numerical feature vectors.
- Captures important word importance while reducing noise.

3️⃣ Model Training
- Model: Logistic Regression.
- Data split: 80% training, 20% testing.
- Stratified sampling ensures balanced classes.
- Model accuracy is displayed in the sidebar.

4️⃣ Prediction
- User inputs news text.
- Text is preprocessed and vectorized.
- Model predicts whether the news is Real or Fake.
- Displays confidence score for the prediction.

## Project Structure
fake-news-detection/
│
├── app.py                 # Streamlit application
├── train.csv              # Training dataset
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation

## Running the Project Locally
1️⃣ Install Dependencies
pip install -r requirements.txt

2️⃣ Run the Streamlit App
streamlit run app.py

3️⃣ Open in Browser
http://localhost:8501

## Dataset
The model is trained on a labeled dataset (train.csv)
Columns used:
author
title
label (0 = Real, 1 = Fake)

## Model Performance
- Model accuracy is automatically evaluated on the test set.
- Accuracy score is displayed in the Streamlit sidebar during runtime.

## Example Output
Fake News 🚨
Confidence (Fake): 91.23%
Real News ✅
Confidence (Real): 87.45%

## Limitations
- Performance depends on the quality and diversity of training data.
- Model relies on textual features only (no source verification).
- May not generalize well to unseen writing styles.

## Future Improvements
- Use advanced models like Random Forest or XGBoost.
- Integrate deep learning models (LSTM / BERT).
- Add news source credibility analysis.
- Deploy the app online (Streamlit Cloud).

## Conclusion

This project demonstrates a complete end-to-end NLP and Machine Learning pipeline for detecting fake news, from data preprocessing to model deployment with an interactive web interface.
