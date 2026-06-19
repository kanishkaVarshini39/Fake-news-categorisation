# Fake News Categorization Pipeline

An end-to-end Natural Language Processing and Machine Learning pipeline built to analyze, clean, cluster, and accurately classify news articles as either **Fake News** or **Factual News**.

---

## 🛠️ Tech Stack & Requirements

The project utilizes Python and core data science libraries. Key dependencies include:
* **Core Data Science:** `pandas`, `matplotlib`, `seaborn`
* **NLP Processing:** `spacy` (with `en_core_web_sm`), `nltk`, `vaderSentiment`
* **Topic Modeling:** `gensim`
* **Machine Learning:** `scikit-learn`

---

## 📁 Repository Structure

```text
fake-news-categorization/
│                 
├── requirements.txt             # Required Python libraries
├── README.md                    # Project documentation 
│
├── data/                        # Local data directory
│   └── fake_news_data.csv       # Dataset containing raw news text
│         
├── EDA.ipynb                                 # Visual analysis, POS tagging, and NER
├── Preprocessing_and_TopicModelling.ipynb    # Text cleaning, sentiment analysis, and token extraction,Unsupervised cluster modeling (LDA/LSI)
└── model_validation.ipynb                    # Supervised classification and metrics
'''

## Execution Order

Because this project is modular, the notebooks must be executed in the following sequential order to pass data correctly through the pipeline:

1. **`EDA.ipynb`**: Explores the raw `fake_news_data.csv`.
2. **`Preprocessing_and_TopicModelling.ipynb`**: Cleans the text, generates features using CountVectorizer, and performs the train/test split. *Note: This notebook outputs a serialized file called `processed_train_test_data.pkl`.*
3. **`model_validation.ipynb`**: Ingests `processed_train_test_data.pkl` to train and evaluate the Logistic Regression and SVM models.

**Note:** Do not run `model_validation.ipynb` until you have successfully executed the Preprocessing_and_TopicModelling notebook, as it relies on the generated pickle file.