"""Train and test the petition topic classifier.

Usage: python src/train.py data/petitions.csv
The file needs the columns petition_text, petition_topic and has_entity.
"""
import re
import sys

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline

SEED = 42
ENTITIES = ["event", "date", "person"]


def entity_flags(value):
    """Turn 'EVENT:NO_DATE:YES_PERSON:NO_' into {'event': 0, 'date': 1, 'person': 0}."""
    found = dict(re.findall(r"(EVENT|DATE|PERSON):(YES|NO)", str(value).upper()))
    return {name: int(found.get(name.upper()) == "YES") for name in ENTITIES}


def prepare(df):
    df = df.dropna(subset=["petition_text", "petition_topic", "has_entity"]).copy()
    df["petition_topic"] = df["petition_topic"].str.strip().str.lower()
    # The same petition text must not appear in both the training and test data.
    df = df.drop_duplicates("petition_text").reset_index(drop=True)
    flags = pd.DataFrame([entity_flags(v) for v in df["has_entity"]])
    return pd.concat([df[["petition_text", "petition_topic"]], flags], axis=1)


def make_model(min_df=5):
    """The vectoriser sits inside the pipeline, so it only ever learns from training data."""
    features = make_column_transformer(
        (TfidfVectorizer(stop_words="english", max_features=10000, ngram_range=(1, 2),
                         min_df=min_df), "petition_text"),
        ("passthrough", ENTITIES),
    )
    return make_pipeline(features, LogisticRegression(class_weight="balanced", max_iter=2000))


def train(df, min_df=5, folds=5):
    data = prepare(df)
    x, y = data.drop(columns="petition_topic"), data["petition_topic"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=SEED)
    # Macro F1 treats small topics as equally important, unlike accuracy.
    search = GridSearchCV(make_model(min_df), {"logisticregression__C": [0.1, 1, 10, 100]},
                          cv=folds, scoring="f1_macro")
    search.fit(x_train, y_train)
    predicted = search.predict(x_test)
    baseline = DummyClassifier().fit(x_train, y_train).score(x_test, y_test)
    scores = {"accuracy": accuracy_score(y_test, predicted),
              "macro_f1": f1_score(y_test, predicted, average="macro"),
              "always_guess_largest_topic": baseline}
    return search.best_estimator_, scores, classification_report(y_test, predicted, zero_division=0)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    _, results, report = train(pd.read_csv(sys.argv[1]))
    print("\n".join(f"{name}: {value:.3f}" for name, value in results.items()))
    print(report)
