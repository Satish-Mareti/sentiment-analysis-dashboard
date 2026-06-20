# 📊 Customer Review Sentiment Analysis

## Overview

Customer Review Sentiment Analysis is a Machine Learning project that automatically classifies customer reviews or tweets as **Positive** or **Negative**. The project helps businesses analyze large volumes of customer feedback efficiently and gain insights into customer satisfaction.

The system is trained using the **Sentiment140 Dataset**, which contains 1.6 million labeled Twitter posts. Two machine learning models were trained and compared, and the best-performing model was deployed through an interactive Streamlit dashboard.

---

## Problem Statement

Businesses receive thousands of customer reviews daily and need an automated way to classify whether the sentiment is positive or negative.

Manual review analysis is time-consuming and inefficient. This project uses Machine Learning to automatically detect customer sentiment and provide real-time predictions.

---

## Dataset

**Dataset:** Sentiment140 Dataset

* Total Records: 1.6 Million Tweets
* Source: Kaggle Sentiment140
* Labels:

  * 0 → Negative Sentiment
  * 4 → Positive Sentiment (converted to 1)

Dataset Link:

https://www.kaggle.com/datasets/kazanova/sentiment140

---

## Technologies Used

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib
* Streamlit

### Machine Learning Techniques

* Text Preprocessing
* TF-IDF Vectorization
* Logistic Regression
* Multinomial Naive Bayes

---

## Project Workflow

1. Load Sentiment140 Dataset
2. Clean and preprocess tweets
3. Convert text into TF-IDF features
4. Split dataset into training and testing sets
5. Train Logistic Regression model
6. Train Naive Bayes model
7. Compare model performance
8. Generate confusion matrices
9. Save the best-performing model
10. Deploy using Streamlit Dashboard

---

## Models Compared

### 1. Logistic Regression

* Algorithm: Logistic Regression
* Features: TF-IDF
* Accuracy: 77.55%

### 2. Multinomial Naive Bayes

* Algorithm: Naive Bayes
* Features: TF-IDF
* Accuracy: 75.71%

---

## Results

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | 77.55%   |
| Naive Bayes         | 75.71%   |

### Best Model

🏆 Logistic Regression

Logistic Regression achieved higher accuracy and better generalization performance on unseen customer reviews.

---

## Features

* Real-time sentiment prediction
* Professional Streamlit dashboard
* Model comparison
* Confusion matrix visualization
* Customer review analysis
* Interactive user interface

---

## Project Structure

```text
sentiment-analysis-dashboard/
│
├── dataset/
├── images/
│   ├── lr_confusion.png
│   └── nb_confusion.png
│
├── models/
│   ├── best_model.pkl
│   └── vectorizer.pkl
│
├── app.py
├── train.py
├── requirements.txt
├── REPORT.md
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Satish-Mareti/sentiment-analysis-dashboard.git
```

Navigate to project folder:

```bash
cd sentiment-analysis-dashboard
```

Create virtual environment:

```bash
py -m venv .venv
```

Activate environment:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run the Application

```bash
streamlit run app.py
```

or

```bash
py -m streamlit run app.py
```

---

## Future Improvements

* LSTM-based sentiment classifier
* BERT-based sentiment analysis
* Multi-class sentiment classification
* Real-time Twitter integration
* Cloud deployment

---

## Author

**Mareti Satish**

B.Tech CSE (AI & Computational Intelligence)
GitHub: https://github.com/Satish-Mareti
