# Multi-Intent Classification using NLP

A Natural Language Processing (NLP) project that identifies multiple intents from a single customer-support message using multi-label text classification.

## Overview

In customer-support systems, users may express more than one requirement in a single message. Traditional single-label classification systems are limited to predicting one intent, which can result in incomplete understanding of user requests.

This project explores a multi-label classification approach to identify one or more intents from customer-support instructions.

The model uses TF-IDF feature extraction and a One-vs-Rest Logistic Regression classifier to predict the relevant intents.

## Objectives

- Understand and analyse customer-support text data.
- Perform data profiling and preprocessing.
- Prepare text features for machine learning.
- Convert intent labels into a multi-label representation.
- Train a classification model to predict multiple intents.
- Evaluate model performance using multi-label classification metrics.

## Dataset

The project uses a customer-support dataset containing **26,872 records** and five columns:

| Column | Description |
|---|---|
| `flags` | Dataset flags associated with records |
| `instruction` | Customer's message or request |
| `category` | Broad customer-support category |
| `intent` | Intent label or labels |
| `response` | Corresponding support response |

The dataset contains 27 distinct intent labels and 11 categories.

**Note:** The dataset file is not included in this repository. You need to provide `customer_support_dataset.csv` separately before running the notebook.

## Technologies Used

- **Python** – Main programming language
- **Pandas** – Data loading, profiling, and manipulation
- **NumPy** – Numerical operations
- **Scikit-learn** – Feature extraction, label encoding, model training, and evaluation
- **NLTK-related text tools / TextBlob and Autocorrect** – Text-processing utilities used in the notebook
- **Matplotlib and Seaborn** – Data visualization
- **Jupyter Notebook / Google Colab** – Development environment

## Project Workflow

### 1. Data Loading and Exploration

- Loaded the customer-support dataset using Pandas.
- Examined dataset dimensions, column types, and descriptive statistics.
- Analysed category and intent distributions.
- Checked for missing values.

### 2. Data Preprocessing

- Normalized intent labels.
- Cleaned text by converting it to lowercase.
- Removed non-alphabetic characters and unnecessary whitespace.
- Prepared intent labels as lists for multi-label classification.

### 3. Feature Extraction

Used `TfidfVectorizer` to convert text instructions into numerical features.

Configuration:
- Maximum features: 3,000
- N-gram range: (1, 2)

### 4. Multi-Label Encoding

Used `MultiLabelBinarizer` to transform intent lists into a binary label matrix, allowing each record to be associated with multiple intent labels.

### 5. Model Training

Implemented a One-vs-Rest classification strategy with Logistic Regression.

- Classifier: Logistic Regression
- Strategy: One-vs-Rest
- Maximum iterations: 1,000
- Train-test split: 80:20
- Random state: 42

### 6. Model Evaluation

Evaluated the model using:
- Hamming Loss
- Micro F1-score
- Macro F1-score
- Subset Accuracy (Exact Match)
- Classification Report

## Results

The notebook reports the following evaluation results:

| Metric | Result |
|---|---:|
| Hamming Loss | 0.00150 |
| Micro F1-score | 97.99% |
| Macro F1-score | 98.00% |
| Subset Accuracy | 96.50% |

These are the results recorded in the notebook's evaluation output. They reflect the notebook's train-test split and should not be interpreted as a guarantee of performance on unseen real-world data.

## How to Run

### Option 1: Google Colab

1. Open the project notebook in Google Colab.
2. Upload `customer_support_dataset.csv` when prompted.
3. Run the notebook cells in sequence.
4. Review the preprocessing, training, and evaluation outputs.

### Option 2: Run Locally

Clone the repository:

```bash
git clone https://github.com/Tanushree162004/Multi-Intent-Classification.git
cd Multi-Intent-Classification
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

Install the main project dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter beautifulsoup4 textblob autocorrect
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook, place `customer_support_dataset.csv` in the expected working directory, and execute the cells.

## Applications

- Customer-support automation
- Conversational AI systems
- Virtual assistants
- Intent detection and routing
- Multi-intent query understanding

## Future Improvements

- Experiment with additional machine learning and transformer-based models.
- Improve generalization through cross-validation and more diverse test data.
- Build an interactive interface for testing user messages.
- Package the trained model for integration with a chatbot or customer-support application.

## Author

**Tanushree Rawat**

- GitHub: https://github.com/Tanushree162004
- LinkedIn: https://www.linkedin.com/in/tanushree1604

---

If you find this project useful, feel free to explore the repository and its implementation.
