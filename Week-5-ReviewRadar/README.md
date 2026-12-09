# ReviewRadar : English and Roman Urdu Sentiment Analysis

ReviewRadar is a sentiment analyser for customer reviews written in English and Roman Urdu. Pakistani brands get thousands of reviews in both languages, often with mixed spelling and code-switching, and reading them all by hand is not realistic. The goal of this project is to classify each review as positive, negative or neutral, and to show which words appear most in each group.

## Problem

Given a review in English, Roman Urdu or a mix of both, predict its sentiment. The main use case is a brand uploading a CSV of reviews and getting back a sentiment breakdown and the top keywords for each sentiment.

## Datasets

| Source | Language | Size | Labels | Used for |
|---|---|---|---|---|
| [UCI Roman Urdu Data Set](https://archive.ics.uci.edu/dataset/458) (Sharf, 2017), CC BY 4.0 | Roman Urdu | 20,229 rows | positive, negative, neutral | Training, validation, test |
| Amazon Multilingual Reviews, English subset (parquet mirror `0xtimi/amazon_reviews_multi`) | English | 18,000 rows (6,000 per class) | Derived from stars: 1-2 negative, 3 neutral, 4-5 positive | Training, validation, test |
| External review file `Sentiment Analysis Data.csv` | Mixed English and Roman Urdu | 5,034 rows, 4,779 after removing overlap | positive, negative, neutral | External test only, never for training |


- The English neutral class comes from 3-star ratings, not from human labelling. A 3-star review is not always neutral, so this is a weak label.
- The UCI Roman Urdu file is mostly reviews, but it also contains general conversation, political statements and personal comments. This affects how the model learns.
- The source of the external file still needs to be confirmed. I have not yet verified whether it is from an e-commerce platform, so I call it an external test set and not an e-commerce test set.

After cleaning (removing one-word reviews, reviews with conflicting labels and exact duplicates), the combined dataset has 36,987 rows. It is split 70/15/15 with stratification by language and label: 25,890 train, 5,548 validation and 5,549 test.

## Approach

**Preprocessing.** Two versions of the text are kept. For the transformer, I only normalise common Roman Urdu spellings (for example "bohat" and "bohot" become "bahut") and remove URLs and repeated letters. Case and punctuation are kept. For TF-IDF and keyword extraction, the text is lowercased and punctuation is removed. Negation words such as "nahi", "not" and "no" are never removed, because they carry sentiment.

**Baseline.** TF-IDF with word 1-2 grams and character 2-5 grams, fed into Logistic Regression with balanced class weights.

**Transformer.** `distilbert-base-multilingual-cased` fine-tuned with a weighted cross-entropy loss, learning rate 2e-5, batch size 32, max length 128 and 5 epochs. The checkpoint is chosen by validation macro F1 only. The test set was used only for the final numbers.

**Evaluation.** Macro F1 is the main metric, because the classes are not perfectly balanced in the real data. I also report accuracy, per-class precision and recall, and per-language results. Differences between the two models are checked with a paired bootstrap (1,000 resamples) to get a 95% confidence interval.

**Keywords.** For each predicted sentiment, I take the terms with the highest average TF-IDF weight. This is keyword extraction, not topic modelling.

## Results

### Internal test set (n = 5,549)

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.669 | 0.671 |
| DistilmBERT (fine-tuned) | 0.675 | 0.678 |

Difference in macro F1: +0.006, 95% CI [-0.007, +0.020]. The interval includes zero, so the transformer is **not clearly better** than the baseline on this test set.

In an earlier run (before the final 5-epoch setting), the transformer was better on English and worse on Roman Urdu. 
### External test set (n = 4,779)

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.737 | 0.665 |
| DistilmBERT (fine-tuned) | 0.721 | 0.643 |

Difference in macro F1: -0.022, 95% CI [-0.036, -0.006]. On this set, the transformer is **worse** than the baseline, and the interval does not include zero.

I expected the transformer to do better on external data, and it did not. This is an honest result, and I have not tuned anything on the external set to change it.

### Training

Validation macro F1 by epoch: 0.651, 0.671, 0.679, 0.677, 0.680. Validation loss starts rising after epoch 2 while F1 stays roughly flat, which points to mild overfitting. The best checkpoint was epoch 5.

## What I learned from the errors

- **Neutral is the hardest class** on both test sets. Neutral reviews are often mistaken for positive or negative, especially when they are short or contain "theek hai" or "acha" with a complaint.
- **Roman Urdu is weaker.** Part of the training data is non-product text, and the model does not separate product sentiment from general sentiment well. Political statements and personal comments appear among the errors.
- **Mixed reviews confuse both models.** Reviews like "price acha hai lekin delivery late thi" have positive and negative parts, and the label depends on how the reviewer weighs them.
- **Keywords are noisy.** Negation words and some generic words still appear near the top. I kept negation words on purpose, because removing them would make "not good" look positive.

## Limitations

- The English neutral label is derived from star ratings, not human annotation.
- The Roman Urdu training data is not all product reviews. A manual audit of 200 random samples is planned, but it is not complete yet, so I cannot report the share of product reviews.
- Roman Urdu has no standard spelling. The normalisation dictionary covers only common variants and misses many others.
- The external test set's source and labelling process are not yet confirmed.
- DistilmBERT was pretrained mostly on standard Urdu script, not Roman Urdu. Performance on Roman Urdu depends heavily on fine-tuning data.
- The model does not handle sarcasm or mixed sentiment well. I have not done a separate study on these.
- Latency on Colab CPU is about 60 ms per review, but Hugging Face Spaces uses a different CPU, so this needs to be measured again after deployment.
- The model is not meant for moderation, hiring, credit or any decision about individuals.

## Demo

- Live app: [add Hugging Face Space link after deployment]
- Demo video: [add link after recording]

**Screenshots:**

- [Single review page]
- [Bulk CSV results page]

## How to run

Clone the repository and install the requirements:

```bash
git clone [your repo url]
cd ReviewRadar
pip install -r requirements.txt
```

Train and evaluate by running the notebook in `notebooks/ReviewRadar.ipynb` on Google Colab with a GPU. The notebook saves the model to `outputs/model/`.

To run the app locally:

```bash
export MODEL_SRC=outputs/model
python app.py
```

Or use the Hub model directly:

```bash
export MODEL_SRC=[your-username]/reviewradar-sentiment-ru-en
python app.py
```

## Project structure

```
ReviewRadar/
├── app.py                    
├── reviewradar_text.py      
├── reviewradar_infer.py     
├── requirements.txt
|── ReviewRadar.ipynb    
├── data/              
│   └── processed/
│       ├── reviewradar_clean.csv
│       └── test_split.csv
└── Results/
    ├── metrics.json
    ├── comparison_table.csv
    ├── error_analysis_internal.csv
    └── error_analysis_external.csv
```

## Licence and data use
 The UCI Roman Urdu data is CC BY 4.0. The Amazon reviews are subject to Amazon's terms, which restrict use, so the trained model should not be used commercially until those terms are checked. The external dataset's licence still needs to be confirmed.

