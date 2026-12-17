# Customer Support Data Processing and Intent Classification

A Python-based data processing and NLP project that analyses customer-support records, performs exploratory data analysis and text preprocessing, and classifies customer queries into relevant intent categories using machine learning.

The project focuses on preparing structured text data for analysis and modelling through data profiling, quality checks, transformation, and feature extraction.

## Project Overview

Customer-support datasets contain large volumes of textual information that need to be processed and analysed before useful insights can be extracted.

This project uses Python and Pandas to examine and prepare customer-support records, followed by an NLP-based classification approach to identify the intent behind customer queries.

**Dataset size:** 26,872 records  
**Categories:** 11  
**Distinct intent labels:** 27

## Tech Stack

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Data Analysis:** Exploratory Data Analysis, Data Profiling
- **Text Processing:** Python Regular Expressions
- **Feature Extraction:** TF-IDF
- **Machine Learning:** Scikit-learn, Logistic Regression
- **Development Environment:** Jupyter Notebook

## Project Workflow

The project follows these major stages:

### 1. Data Loading and Exploration
- Loaded the customer-support dataset using Pandas.
- Examined dataset dimensions, columns, and data types.
- Analysed category and intent distributions.
- Explored text records to understand the dataset structure.

### 2. Data Profiling and Quality Checks
- Checked for missing values across dataset columns.
- Examined unique values and category distributions.
- Analysed the structure and consistency of customer-support records.
- Used descriptive statistics and exploratory analysis to understand the data.

### 3. Data Preprocessing and Transformation
- Converted text into lowercase.
- Removed unwanted characters using regular expressions.
- Standardised whitespace and prepared text for further processing.
- Prepared intent labels for machine learning.

### 4. Feature Engineering
- Applied TF-IDF (Term Frequency-Inverse Document Frequency) to convert text into numerical features.
- Configured feature extraction with a maximum of 3,000 features and unigram/bigram combinations.

### 5. Model Development
- Implemented Logistic Regression using Scikit-learn.
- Used One-vs-Rest classification in the existing notebook.
- Split the dataset into training and testing subsets.

### 6. Model Evaluation
The notebook includes evaluation using:
- Hamming Loss
- Micro F1 Score
- Macro F1 Score
- Subset Accuracy

The saved notebook outputs report approximately 97.99% Micro F1, 98.00% Macro F1, and 96.50% Subset Accuracy. These are the existing notebook results and should be treated as preliminary until the data leakage and classification formulation issues are corrected and the model is rerun.

## Repository Structure

```text
Multi-Intent-Classification/
│
├── Multi-Intent-Classification.ipynb
├── README.md
└── dataset/
    └── customer_support_data.csv
```

*Note: Adjust the filenames and folder structure above to match the actual files in the repository. The dataset folder is illustrative if the dataset is not committed.*

## How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/Tanushree162004/Multi-Intent-Classification.git
```

2. Navigate to the project directory:

```bash
cd Multi-Intent-Classification
```

3. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

4. Launch Jupyter Notebook:

```bash
jupyter notebook
```

5. Open the project notebook and run the cells.

Ensure the dataset is available at the file path referenced in the notebook.

## Future Improvements

The following enhancements are planned to make the project more suitable for data engineering applications:

- Build a reusable data ingestion process for loading source datasets.
- Implement automated data validation for missing values, duplicates, invalid records, and schema consistency.
- Develop modular data transformation functions.
- Store processed records in PostgreSQL or MySQL.
- Build an end-to-end ETL workflow for extracting, transforming, and loading data.
- Automate recurring data processing tasks.
- Improve model evaluation by preventing data leakage and validating the classification approach.

## Key Learning Outcomes

- Working with structured datasets using Python and Pandas.
- Performing data profiling and exploratory data analysis.
- Applying data preprocessing and transformation techniques.
- Converting textual data into numerical features.
- Developing and evaluating machine learning classification models.
- Understanding the importance of data quality before downstream analysis.

## Author

**Tanushree Rawat**

- GitHub: https://github.com/Tanushree162004
- LinkedIn: https://www.linkedin.com/in/tanushree1604
