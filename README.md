# Twitter Sentiment Analysis with PySpark

## Overview

This project builds a **multi-class Twitter sentiment classification system** using **Apache Spark / PySpark MLlib**.  
The goal is to classify tweets into four sentiment categories:

- Negative
- Positive
- Neutral
- Irrelevant

The notebook demonstrates a complete machine learning workflow for large-scale text classification, including data inspection, preprocessing, feature engineering, model training, model comparison, and final model selection.

---

## Project Motivation

Social media platforms generate large volumes of text data every day. Understanding sentiment from tweets can help businesses, brands, and product teams monitor public opinion, identify customer dissatisfaction, and react quickly to trends.

This project focuses on building a scalable text classification pipeline using PySpark instead of only local Python tools. That makes the workflow more suitable for larger datasets and distributed processing environments.

---

## Dataset

The project uses Twitter sentiment datasets:

```text
twitter_training.csv
twitter_validation.csv
```

Each record contains information such as:

- Tweet ID
- Entity / topic
- Sentiment label
- Tweet content

The target variable is:

```text
sentiment
```

The sentiment labels are:

```text
Negative, Positive, Neutral, Irrelevant
```

---

## Exploratory Data Analysis

During the analysis, the dataset was inspected for schema, duplicated records, missing values, and class distribution.

### Sentiment Distribution

![Sentiment Distribution](assets/sentiment_distribution.png)

The dataset contains all four sentiment classes, with **Negative** and **Positive** being the most frequent labels.

### Average Tweet Length by Sentiment

![Average Tweet Length](assets/avg_tweet_length.png)

Tweet length was added as an additional feature because message length may carry useful information for sentiment classification.

---

## Data Cleaning and Preprocessing

The preprocessing stage includes:

1. Loading train and validation datasets with Spark
2. Removing duplicated records
3. Handling missing values
4. Cleaning malformed validation rows
5. Dropping unnecessary columns:
   - `Tweet ID`
   - `entity`
6. Adding an `is_test` column to separate training and validation records after combining datasets
7. Creating a `length` feature based on tweet character length

The validation dataset required additional handling because some tweet content contained line breaks and irregular formatting.

---

## Feature Engineering Pipeline

The text feature pipeline was implemented using PySpark ML components.

### Pipeline Overview

![Pipeline Overview](assets/pipeline_overview.png)

The pipeline includes:

### 1. StringIndexer

Converts sentiment labels into numeric labels.

```python
StringIndexer(inputCol="sentiment", outputCol="label")
```

### 2. Tokenizer

Splits tweet content into tokens.

```python
Tokenizer(inputCol="Tweet content", outputCol="token_text")
```

### 3. StopWordsRemover

Removes common stop words from tokenized text.

```python
StopWordsRemover(inputCol="token_text", outputCol="stop_tokens")
```

### 4. CountVectorizer

Converts tokens into term frequency vectors.

```python
CountVectorizer(inputCol="stop_tokens", outputCol="c_vec")
```

### 5. IDF

Applies TF-IDF weighting.

```python
IDF(inputCol="c_vec", outputCol="tf_idf")
```

### 6. VectorAssembler

Combines TF-IDF vectors with tweet length into the final feature vector.

```python
VectorAssembler(inputCols=["tf_idf", "length"], outputCol="features")
```

---

## Models Trained

Several classification models were trained and evaluated:

1. Naive Bayes
2. Logistic Regression
3. Random Forest
4. Decision Tree

The goal was to compare different modeling approaches and select the best-performing model for sentiment classification.

---

## Model Performance

![Model Comparison](assets/model_comparison.png)

| Model | Score |
|---|---:|
| Naive Bayes | 0.8777 |
| Logistic Regression | 0.9112 |
| Random Forest | 0.1579 |
| Decision Tree | 0.2913 |

### Best Model

The best-performing model was:

```text
Logistic Regression
```

Logistic Regression achieved the highest score of approximately:

```text
0.91
```

This model performed better than Naive Bayes and significantly outperformed tree-based models in this text classification task.

---

## Confusion Matrix

### Logistic Regression

![Logistic Regression Confusion Matrix](assets/logistic_regression_confusion_matrix.png)

The confusion matrix shows that Logistic Regression performs strongly across most sentiment classes, especially for Negative, Positive, and Neutral tweets.

---

## Key Findings

- Text classification works well with a TF-IDF-based feature pipeline.
- Logistic Regression performed best among the tested models.
- Random Forest and Decision Tree performed poorly on sparse high-dimensional text features.
- Adding tweet length as an additional feature provides extra signal for classification.
- Cleaning malformed validation rows was important for reliable evaluation.

---

## Why Logistic Regression Worked Well

Logistic Regression is often effective for text classification because TF-IDF creates high-dimensional sparse vectors. Linear models can handle these features efficiently, while tree-based models may struggle with sparse text representations.

This explains why Logistic Regression and Naive Bayes performed much better than Random Forest and Decision Tree in this project.

---

## Tech Stack

- Python
- Apache Spark
- PySpark
- Spark MLlib
- Pandas
- Matplotlib
- Google Colab

---

## Project Structure

```text
.
├── 3_Classification_Twitter_Sentiment_Analysis.ipynb
├── README.md
└── assets/
    ├── sentiment_distribution.png
    ├── avg_tweet_length.png
    ├── pipeline_overview.png
    ├── model_comparison.png
    └── logistic_regression_confusion_matrix.png
```

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/anhsown/twitter-sentiment-analysis-pyspark.git
cd twitter-sentiment-analysis-pyspark
```

### 2. Install dependencies

```bash
pip install pyspark findspark pandas matplotlib
```

### 3. Run the notebook

Open the notebook:

```text
3_Classification_Twitter_Sentiment_Analysis.ipynb
```

Run all cells in order.

> Note: The original notebook was developed in Google Colab and includes setup steps for Google Drive, Java, and Spark.

---

## Example Use Case

A business can use this model to classify tweets about a brand, product, or service.

Example:

```text
Tweet: "The new update is terrible. The app keeps crashing."
Predicted sentiment: Negative
```

This can support:

- Brand monitoring
- Customer feedback analysis
- Product issue detection
- Social media analytics

---

## Limitations

- The model relies on TF-IDF features and does not use contextual embeddings.
- Sarcasm and slang may still be difficult to classify.
- Dataset formatting issues required manual cleaning logic.
- Tree-based models were not suitable for this sparse text representation.

---

## Future Improvements

Potential improvements include:

- Use transformer models such as BERT or RoBERTa
- Add hyperparameter tuning for Logistic Regression
- Add MLflow experiment tracking
- Deploy the model using FastAPI
- Build a Streamlit dashboard for real-time sentiment classification
- Improve text normalization for URLs, mentions, hashtags, and emojis

---

## Conclusion

This project demonstrates a scalable sentiment classification pipeline using PySpark.  
The final selected model, **Logistic Regression**, achieved the best performance among the tested models and proved to be suitable for sparse TF-IDF text features.

The key takeaway is:

> For traditional NLP pipelines with sparse TF-IDF features, simple linear models can outperform more complex tree-based models.

---

## Author

**Mai Anh Son**  
GitHub: [anhsown](https://github.com/anhsown)
