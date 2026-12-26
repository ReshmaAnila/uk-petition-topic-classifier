import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from train import entity_flags, prepare, train

WORDS = {"education": "school teachers pupils exams", "health": "hospital nurses patients doctors",
         "environment": "trees rivers wildlife pollution"}


def sample(n=40):
    return pd.DataFrame([
        {"petition_text": f"Petition {topic} {i}: protect {words}", "petition_topic": topic.title(),
         "has_entity": "EVENT:NO_DATE:YES_PERSON:NO_"}
        for topic, words in WORDS.items() for i in range(n)])


def test_entity_flags_read_yes_and_no():
    assert entity_flags("EVENT:NO_DATE:YES_PERSON:NO_") == {"event": 0, "date": 1, "person": 0}
    assert entity_flags("EVENT:NO_DATE:NO_PERSON:NO_") == {"event": 0, "date": 0, "person": 0}


def test_prepare_removes_repeats_and_missing_rows():
    df = pd.concat([sample(2), sample(2), pd.DataFrame([{"petition_text": None}])])
    assert len(prepare(df)) == 6
    assert set(prepare(df)["petition_topic"]) == set(WORDS)


def test_model_learns_clear_topics():
    _, scores, _ = train(sample(), min_df=1, folds=3)
    assert scores["macro_f1"] > 0.95 > scores["always_guess_largest_topic"]
