# UK Petition Topic Classifier

[![Tests](https://github.com/ReshmaAnila/uk-petition-topic-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/ReshmaAnila/uk-petition-topic-classifier/actions/workflows/tests.yml)

This was coursework for my MSc in Data Science, and it was marked 90%. The model reads a UK petition and puts it into one of seven policy areas, using TF-IDF and logistic regression in scikit-learn.

Someone in a council or government team has to read each petition before it goes to the right department. A suggested topic would give them a head start, though a person should still check it.

The topics are very uneven. The test set had 480 petitions about the environment and only 12 about London, which is why the results are shown for each topic.

## How well it works

1. 90% of unseen petitions were sorted correctly (1,773 test petitions, macro F1 0.897). Always guessing the largest topic would get 27%.
2. The simplest model won. Logistic regression beat a support vector machine and an SGD classifier.
3. Economy, labour and welfare was hardest, with the lowest precision (0.83).

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| **Logistic regression** | **90.0%** | **0.90** |
| SGD classifier | 88.9% | 0.88 |
| Support vector machine | 88.5% | 0.88 |

![Bar chart: F1 scores by topic range from 0.87 for economy, labour and welfare to 0.93 for environment and animal welfare](charts/f1_by_topic.png)

## How it works

1. Clean the text and topic names.
2. Turn words and word pairs into numbers with TF-IDF.
3. Give smaller topics more weight, because the topics are uneven.
4. Tune the model with 5-fold cross-validation, then test it on petitions it has not seen.

## Problems in the first version

A later review of the notebook found these problems. They are fixed in [`src/train.py`](src/train.py):

| Problem | Fix |
|---|---|
| **Three features did nothing.** The code searched for the word `EVENT` in text like `EVENT:NO_DATE:YES_PERSON:NO_`, so the answer was always yes | Read the YES or NO after each name |
| **The word list was built before splitting the data**, so it saw the test petitions | Put it inside the pipeline, so it learns from training data only |
| **Repeated petitions could be in both training and test data** | Remove repeats first |
| **Tuning used accuracy**, which favours large topics | Tune on macro F1 |

The scores above come from the original notebook. The full dataset is no longer available, so the corrected version has not been measured on it. The new code is tested on small made-up examples.

## What is not included

The original project also tried to predict which petitions were "important". That part was removed because the labels came from a keyword list and there were only 16 to 18 test petitions, too few to trust any score.

## Run it yourself

```bash
pip install -r requirements.txt
python src/train.py data/petitions.csv
```

The file needs the columns `petition_text`, `petition_topic` and `has_entity`. To run the tests: `pip install pytest`, then `pytest`.

## Limitations

- Training accuracy was 99.6%, so the model overfits.
- London had only 12 test petitions, so its score is unreliable.
- A petition can cover several topics, but the model picks one.
- It should suggest a topic for a person to check, not decide alone.

## Data

The data was supplied for a university module on my MSc and is not included here.
