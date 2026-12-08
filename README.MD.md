# AI-Based Sentiment and Emotion Analysis

A Natural Language Processing (NLP) project that takes a sentence as input and produces **two predictions**:
- **Emotion prediction** using an XGBoost classifier.
- **Sentiment prediction** using Opinion Lexicon-based features and a Gradient Boosting classifier.

The project was developed in two separate Google Colab notebooks. The trained models and their supporting files are saved with Pickle and loaded together in the combined prediction workflow.

## Project files

| File | Description |
|---|---|
| `emotion.ipynb` | Data preparation, training and evaluation of the emotion model |
| `Sentimenthw.ipynb` | Data preparation, training and evaluation of the sentiment model, plus combined prediction code |
| `combined_emotion.csv` | Dataset used for emotion classification |
| `combined_sentiment_data.csv` | Dataset used for sentiment classification |

## Datasets

### 1. Emotion dataset — `combined_emotion.csv`

The supplied CSV contains **422,746 rows and 2 columns**:
- `sentence`: text input
- `emotion`: target label

The six labels present in the supplied file are `joy`, `sad`, `anger`, `fear`, `love`, and `suprise` (the spelling `suprise` is how it appears in the dataset).

The supplied file has no missing values and contains 6,623 duplicate rows. The notebook removes duplicate rows before training.

### 2. Sentiment dataset — `combined_sentiment_data.csv`

The supplied CSV contains **3,309 rows and 2 columns**:
- `sentence`: text input
- `sentiment`: target label

The two labels are `positive` and `negative`.

The supplied file has no missing values and contains 19 duplicate rows. The notebook removes duplicate rows before training.

*The row counts above are the original uploaded CSV sizes, before duplicate removal.*

## Project workflow

Both notebooks follow these general steps:
1. Import the required Python libraries.
2. Load the corresponding CSV file with Pandas.
3. Inspect the data, columns, missing values and duplicate rows.
4. Remove duplicate rows.
5. Convert the sentence text to lowercase.
6. Remove characters other than English letters and whitespace using regular expressions.
7. Split the data into training and testing sets with an 80:20 ratio, `random_state=42`, and `stratify` set to the target labels.
8. Build features and train the task-specific classifier.
9. Evaluate the predictions.
10. Save the trained model and required supporting objects as Pickle files.

## Emotion analysis

**Notebook:** `emotion.ipynb`

### Preprocessing
- Remove duplicate rows.
- Convert `sentence` values to lowercase.
- Apply the regular expression `[^a-zA-Z\s]` to remove non-English-letter characters other than whitespace.
- Use `sentence` as the input (`X`) and `emotion` as the target (`y`).

### Feature extraction: CountVectorizer

`CountVectorizer(max_features=10000)` converts the cleaned sentences into word-count feature vectors. The vectorizer is fitted on the training text and then used to transform the test text.

A `LabelEncoder` converts the emotion labels into numeric values for model training. The fitted encoder is later used to convert the predicted numeric label back to its original emotion name.

### Classifier: XGBoost

The notebook trains an `XGBClassifier` with the following parameters:

| Parameter | Value |
|---|---:|
| `n_estimators` | 100 |
| `max_depth` | 6 |
| `learning_rate` | 0.1 |
| `objective` | `multi:softprob` |
| `eval_metric` | `mlogloss` |
| `random_state` | 42 |
| `n_jobs` | -1 |

### Evaluation

The notebook uses accuracy, a classification report and a confusion matrix to evaluate the model.

**Recorded test accuracy: 87.39%** (on the notebook's 20% test split).

### Saved emotion artifacts

- `emotion_model.pkl` — trained XGBoost classifier
- `emotion_vectorizer.pkl` — fitted CountVectorizer
- `emotion_label_encoder.pkl` — fitted LabelEncoder

All three files are required for the notebook's emotion prediction workflow.

## Sentiment analysis

**Notebook:** `Sentimenthw.ipynb`

### Preprocessing
- Remove duplicate rows.
- Convert `sentence` values to lowercase.
- Remove characters other than English letters and whitespace.
- Replace repeated whitespace with a single space and strip leading/trailing whitespace.

### Feature extraction: NLTK Opinion Lexicon

The notebook downloads and uses the NLTK Opinion Lexicon. It creates sets of positive and negative words from:
- `opinion_lexicon.positive()`
- `opinion_lexicon.negative()`

For each sentence, the `opinion_features()` function calculates three numeric features:

| Feature | Description |
|---|---|
| `positive_count` | Number of sentence words found in the positive word set |
| `negative_count` | Number of sentence words found in the negative word set |
| `sentiment_score` | `positive_count - negative_count` |

These three columns are used as the classifier input. The target column is `sentiment`.

### Classifier: Gradient Boosting

The notebook trains a Scikit-learn `GradientBoostingClassifier` with:

| Parameter | Value |
|---|---:|
| `n_estimators` | 100 |
| `learning_rate` | 0.1 |
| `max_depth` | 3 |
| `random_state` | 42 |

### Evaluation

The notebook evaluates the classifier using accuracy and a classification report.

**Recorded test accuracy: 75.68%** (on the notebook's 20% test split).

### Saved sentiment artifacts

- `sentiment_model.pkl` — trained Gradient Boosting classifier
- `sentiment_positive_words.pkl` — positive Opinion Lexicon word set
- `sentiment_negative_words.pkl` — negative Opinion Lexicon word set

The positive and negative word sets are needed to calculate the same three features when making predictions on new text.

## Combined prediction

The combined prediction code is included at the end of `Sentimenthw.ipynb`. It loads all six saved Pickle files:

1. Emotion model, vectorizer and label encoder.
2. Sentiment model and positive/negative word sets.

When a user enters a sentence, the code:
1. Keeps the original sentence for display.
2. Converts the input to lowercase.
3. Removes non-English-letter characters and normalizes whitespace.
4. Uses the fitted CountVectorizer to transform the cleaned sentence.
5. Predicts the emotion with the XGBoost model and converts the encoded output to its emotion label with the LabelEncoder.
6. Counts positive and negative Opinion Lexicon words in the cleaned sentence.
7. Calculates the sentiment score.
8. Passes the three sentiment features to the Gradient Boosting model.
9. Prints the input sentence, predicted emotion and predicted sentiment.

Example output format (illustrative):

```text
Enter a sentence: I am very happy with the result
Input Sentence: I am very happy with the result
Predicted Emotion: joy
Predicted Sentiment: positive
```

The example shows the output format; the actual labels are determined by the saved models.

## Results

| Task | Feature method | Classifier | Recorded test accuracy |
|---|---|---|---:|
| Emotion | CountVectorizer (10,000 max features) | XGBoost | 87.39% |
| Sentiment | NLTK Opinion Lexicon (3 features) | Gradient Boosting | 75.68% |

These are the results stored in the supplied notebook outputs. They are test-set results and do not guarantee the same performance on other data.

## Technologies and libraries

- Python
- Google Colab and Google Drive
- Pandas and NumPy
- Regular Expressions (`re`)
- NLTK Opinion Lexicon
- Scikit-learn
- XGBoost
- Matplotlib and Seaborn
- Pickle

## How to run

### Run the training notebooks in Google Colab

1. Upload the two CSV datasets and both notebooks to Google Drive.
2. Open `emotion.ipynb` in Google Colab.
3. Mount Google Drive if needed and check the CSV path in the notebook.
4. Run the cells in order to preprocess the data, train/evaluate the emotion model and save its three Pickle files.
5. Open `Sentimenthw.ipynb`.
6. Mount Google Drive and check the sentiment CSV path.
7. Run the cells in order to preprocess the data, create Opinion Lexicon features, train/evaluate the sentiment model and save its three Pickle files.
8. Make sure all six Pickle files are in the directory referenced by the combined prediction code.
9. Run the combined prediction cell and enter a sentence when prompted.

### Dependencies

Install these packages in the Colab environment if they are not already available:

```bash
pip install pandas numpy scikit-learn xgboost nltk matplotlib seaborn
```

The sentiment notebook downloads the Opinion Lexicon with:

```python
import nltk
nltk.download('opinion_lexicon')
```

### File paths

The supplied notebooks refer to this Google Drive directory:

```text
/content/drive/MyDrive/archive (7)/archive/
```

Update the CSV and Pickle paths if your files are stored in a different directory.

## Suggested repository structure

```text
sentiment-emotion-analysis/
├── combined_emotion.csv
├── combined_sentiment_data.csv
├── emotion.ipynb
├── Sentimenthw.ipynb
├── emotion_model.pkl
├── emotion_vectorizer.pkl
├── emotion_label_encoder.pkl
├── sentiment_model.pkl
├── sentiment_positive_words.pkl
├── sentiment_negative_words.pkl
└── README.md
```

The Pickle files are created by running the notebooks. If you do not include these generated files in your repository, users must run the training notebooks before running the combined prediction code.

## Limitations

- The emotion and sentiment tasks use separate datasets and separately trained classifiers.
- The emotion model uses word-count features; it does not explicitly model word order or contextual meaning.
- The sentiment pipeline relies on positive/negative lexicon word counts. This feature method may not capture context, sarcasm or negation reliably.
- Text cleaning retains English letters and whitespace, so the current preprocessing is intended for English text.
- Performance may vary on text that differs from the training datasets.

---

## Project summary

**Sentiment and Emotion Analysis Using AI** combines an XGBoost-based emotion classifier with an Opinion Lexicon feature extraction and Gradient Boosting sentiment classifier. The combined workflow accepts one sentence and returns both an emotion prediction and a sentiment prediction.
