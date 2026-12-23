# Movie Review Sentiment Prediction

Predicts whether a movie review is positive or negative.

## Dataset
IMDB dataset with 50,000 reviews (not included in this repository).

## Steps
1. Removed duplicates and cleaned the text
2. Converted text to numbers using TF-IDF
3. Trained Logistic Regression (80/20 split)
4. Accuracy: about 89%
5. Built a web app using Streamlit

## How to run
1. Download the IMDB dataset as IMDB_Dataset.csv
2. Run all cells in the notebook
3. Move model.pkl and tfidf.pkl into the APP folder
4. cd APP
5. streamlit run app.py
