News Category Classification – Project Report
🔹 Project Overview

This project focuses on multi-class text classification using the News Category Dataset (42 unique classes). The goal was to predict the category of a news article based on its textual content (headline + short description).

🔹 Workflow

Data Exploration

Dataset size: ~210K news articles

Features: headline, short_description, category, authors, link, date

Target variable: category

Preprocessing

Combined headline + short_description → text

Text cleaning: lowercasing, removing numbers, punctuation, stopwords

Lemmatization with SpaCy

Created clean_text column for modeling

Feature Engineering

Converted text into numerical features using TF-IDF (max_features=1000)

Modeling

Logistic Regression:

Accuracy ~48%

Better balance across some minority classes

XGBoost (multi:softmax):

Accuracy ~49%

Stronger performance on majority classes, but weaker on small ones

Evaluated with precision, recall, F1-score

🔹 Key Learnings

Preprocessing in NLP (stopwords, lemmatization) has a big impact on results.

Logistic Regression can be competitive with XGBoost for sparse text data.

Training time for XGBoost on CPU was high (~15 min per run), which highlighted the importance of efficient vectorization and hardware acceleration.

Multi-class classification in imbalanced datasets is challenging; performance varies widely across classes.

🔹 Next Steps

Experiment with Word Embeddings (Word2Vec, GloVe, FastText) instead of TF-IDF

Try Deep Learning models (LSTM, BiLSTM, GRU, Transformer-based models like BERT)

Hyperparameter tuning to improve class-level balance

Consider class rebalancing techniques (oversampling/undersampling, class weights)