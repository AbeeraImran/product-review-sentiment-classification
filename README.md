# Product Review Sentiment Classification

## Overview
Online product reviews represent a significant source of information for customers and e-commerce platforms. This project focuses on binary sentiment classification of Amazon product reviews using classical machine learning techniques. We implemented and compared Logistic Regression and Linear Support Vector Machine (SVM) models, utilizing TF-IDF vectorization to transform raw text into numerical features.

## Dataset
The project utilizes the benchmark Amazon product reviews dataset. 
* **Training Set:** 3.6 million reviews
* **Testing Set:** 400,000 reviews
* **Labels:** Perfectly balanced between `label_1` (negative sentiment) and `label_2` (positive sentiment).

*Note: The datasets (`train.ft.txt.bz2` and `test.ft.txt.bz2`) are extremely large and are not included in this repository. You will need to download them and place them in the appropriate directory to run the notebook.*

## Methodology
The pipeline consists of the following steps:
* **Data Loading:** Custom functions using the `bz2` library to read compressed text files line-by-line.
* **Text Preprocessing:** Lowercasing, removal of embedded labels and non-alphabetic characters, tokenization using NLTK, and removal of English stopwords.
* **Feature Extraction:** Converting preprocessed text into numerical features using TF-IDF vectorization (resulting in over 2.1 million unique terms).
* **Modeling:** Training Logistic Regression (`solver='liblinear'`) and Linear Support Vector Machine (`LinearSVC`) models.

## Results
Both models demonstrated strong performance in sentiment classification, achieving over 90% accuracy.
* **Logistic Regression:** 90.25% Accuracy
* **Support Vector Machine (LinearSVC):** 90.05% Accuracy

*Note: While both models performed exceptionally well, Logistic Regression showed a marginal edge in raw accuracy on the test set, while the SVM demonstrated robust decision boundaries.*

## How to Run
1. Clone the repository to your local machine.
2. Install the required dependencies using `pip install -r requirements.txt`.
3. Download the NLTK data required for tokenization by running `nltk.download('punkt_tab')` and `nltk.download('stopwords')` in your Python environment.
4. Update the file paths in `notebooks/ML_proj.ipynb` to point to your local copies of the dataset.
5. Run the Jupyter Notebook cells sequentially.