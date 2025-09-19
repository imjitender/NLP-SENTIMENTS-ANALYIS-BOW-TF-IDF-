# NLP-SENTIMENTS-ANALYIS-BOW-TF-IDF

# Emotion Detection from Text using NLP and Scikit-Learn

**Project Objective:** To build and evaluate various machine learning models for classifying text into six distinct emotions: sadness, anger, love, surprise, fear, and joy.

**Workflow:**
1.  **Data Loading & Initial Exploration:** Load the dataset and perform an initial analysis.
2.  **Text Preprocessing:** Clean the text data by converting it to lowercase, removing punctuation, numbers, stopwords, and other noise.
3.  **Feature Engineering:** Convert the cleaned text into numerical vectors using `CountVectorizer` (Bag of Words) and `TfidfVectorizer`.
4.  **Model Training:** Train and compare the performance of `Multinomial Naive Bayes` and `Logistic Regression` classifiers.
5.  **Evaluation:** Assess the models based on accuracy and other metrics like precision, recall, and F1-score.

**Libraries Used:** `Pandas`, `NLTK`, `Scikit-learn`, `Seaborn`, `Matplotlib`

# Emotion Detection from Text using Natural Language Processing 💬

This project focuses on building a machine learning model to classify text into one of six basic emotions: **joy, sadness, anger, fear, love, and surprise**. It's a classic multi-class text classification problem that leverages various NLP techniques for text preprocessing and feature extraction.


---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Model Performance](#-model-performance)
- [Technologies Used](#-technologies-used)
- [How to Run This Project](#-how-to-run-this-project)

---

## 📝 Project Overview

The goal of this project is to accurately predict the emotion conveyed in a given text sentence. The process involves several key NLP steps:
1.  **Data Cleaning:** Preparing the raw text data by removing noise and irrelevant information.
2.  **Feature Extraction:** Transforming the cleaned text into a numerical format that machine learning models can understand.
3.  **Model Training & Evaluation:** Building and comparing different classification models to find the best performer.

This project demonstrates a fundamental NLP pipeline from raw text to a predictive model.

---

## 💾 Dataset

The dataset used is `train.txt`, which contains two columns:
- **text**: The sentence or text snippet.
- **emotions**: The corresponding emotion label.

The data is separated by semicolons (`;`). There are 16,000 text samples in the training set, categorized into the following six emotions:
- `sadness` 😢
- `anger` 😠
- `love` ❤️
- `surprise` 😮
- `fear` 😨
- `joy` 😄

---

## ⚙️ Project Workflow

The project follows a systematic machine learning pipeline:

1.  **Data Loading:** The `train.txt` file is loaded into a Pandas DataFrame.
2.  **Text Preprocessing:** A series of cleaning steps are applied to the text data:
    - **Lowercase Conversion:** All text is converted to lowercase to ensure uniformity.
    - **Punctuation Removal:** All punctuation marks are removed.
    - **Number Removal:** Digits are stripped from the text.
    - **Stopword Removal:** Common English stopwords (e.g., "the", "a", "is") are removed using NLTK's corpus to reduce noise.
3.  **Label Encoding:** The categorical emotion labels (e.g., 'sadness') are converted into numerical IDs (e.g., 0).
4.  **Feature Extraction (Vectorization):** The preprocessed text is converted into numerical vectors using two popular methods:
    - **Bag of Words (`CountVectorizer`):** Represents text by the frequency of each word.
    - **TF-IDF (`TfidfVectorizer`):** Represents text by the importance of each word in a document relative to the entire corpus.
5.  **Model Training:** The data is split into training (80%) and testing (20%) sets. Three different models were trained and evaluated:
    - Multinomial Naive Bayes with Bag of Words
    - Multinomial Naive Bayes with TF-IDF
    - Logistic Regression with TF-IDF

---

## 📊 Model Performance

The models were evaluated based on their accuracy on the test set. The results are summarized below:

| Model                       | Vectorizer       | Test Accuracy |
| --------------------------- | ---------------- | ------------- |
| Multinomial Naive Bayes     | Bag of Words     | 76.78%        |
| Multinomial Naive Bayes     | TF-IDF           | 66.09%        |
| **Logistic Regression** | **TF-IDF** | **86.16%** |

**Conclusion:** The **Logistic Regression** model using **TF-IDF** features achieved the highest accuracy of **86.16%** and is the best-performing model for this task.

---

## 🛠️ Technologies Used

- **Programming Language:** Python 3
- **Libraries:**
  - `Pandas`: For data manipulation and analysis.
  - `NLTK (Natural Language Toolkit)`: For text preprocessing, tokenization, and stopword removal.
  - `Scikit-learn`: For feature extraction, model building, and evaluation.
  - `Matplotlib` & `Seaborn`: For data visualization.
  - `Jupyter Notebook`: As the development environment.

---

## 🚀 How to Run This Project

To replicate this project on your local machine, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
    cd your-repo-name
    ```

2.  **Install the required libraries:**
    It's recommended to use a virtual environment.
    ```bash
    pip install pandas numpy matplotlib seaborn nltk scikit-learn
    ```

3.  **Download NLTK data:**
    Run the following commands in a Python interpreter to download the necessary NLTK packages.
    ```python
    import nltk
    nltk.download('stopwords')
    nltk.download('punkt')
    ```

4.  **Ensure the dataset is present:**
    Make sure the `train.txt` file is in the same directory as the Jupyter Notebook.

5.  **Run the notebook:**
    Open and run the `NLP_PROJECT_EMOTIONS.ipynb` file in Jupyter Notebook or JupyterLab.
    ```bash
    jupyter notebook NLP_PROJECT_EMOTIONS.ipynb
    ```
