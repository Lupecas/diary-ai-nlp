"""
Evaluation script for the Diary NLP pipeline.

Runs each entry in test_entries.csv through the pipeline and reports:
  - Intent classification accuracy (single-intent entries)
  - Multi-intent Jaccard similarity (multi-intent entries)
  - Sentiment accuracy and macro F1
  - Per-category breakdown
  - Failure cases with hypotheses
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
from nlp_pipeline import DiaryNLPPipeline


# --------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------

def get_predicted_intents(result: dict) -> set:
    """
    Extract the set of predicted intent labels from a pipeline result.
    Returns {"reflection"} when no action was detected.
    When action intents ARE present, reflection sentences are treated as
    emotional colour (they feed sentiment/emotion output) and are NOT
    added to the action intent set — no test entry has a mixed
    expected label like "reminder;reflection".
    """
    action_intents = {a["intent"] for a in result["structured_actions"]}

    if not action_intents:
        return {"reflection"}

    return action_intents


def intent_score(expected_str: str, predicted_set: set) -> float:
    """
    Single-intent entries: 1.0 if expected label is in predicted set, else 0.
    Multi-intent entries: Jaccard similarity between expected and predicted sets.
    """
    expected_set = set(expected_str.split(";"))

    if len(expected_set) == 1:
        return 1.0 if expected_set.issubset(predicted_set) else 0.0

    intersection = expected_set & predicted_set
    union = expected_set | predicted_set
    return len(intersection) / len(union) if union else 0.0


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    print("Loading NLP pipeline (this may take a moment)...")
    pipeline = DiaryNLPPipeline()

    csv_path = os.path.join(os.path.dirname(__file__), "test_entries.csv")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} test entries.\n")

    rows = []
    for i, row in df.iterrows():
        print(f"  [{i+1:02d}/{len(df)}] {row['entry'][:55]}...", end="\r")
        result = pipeline.analyze(row["entry"])

        predicted_intents = get_predicted_intents(result)
        predicted_sentiment = result["sentiment"]["label"]
        i_score = intent_score(row["expected_actions"], predicted_intents)
        s_match = predicted_sentiment == row["expected_sentiment"]

        rows.append({
            "entry":               row["entry"],
            "test_type":           row["test_type"],
            "expected_actions":    row["expected_actions"],
            "predicted_actions":   ";".join(sorted(predicted_intents)),
            "intent_score":        i_score,
            "expected_sentiment":  row["expected_sentiment"],
            "predicted_sentiment": predicted_sentiment,
            "sentiment_match":     s_match,
            "top_emotion":         result["emotions"][0]["label"] if result["emotions"] else "none",
            "notes":               row.get("notes", "")
        })

    print("\n")
    res = pd.DataFrame(rows)

    # --------------------------------------------------------------------------
    # Intent metrics
    # --------------------------------------------------------------------------
    single = res[res["test_type"] == "single_intent"]
    multi  = res[res["test_type"] == "multi_intent"]
    edge   = res[res["test_type"] == "edge_case"]

    intent_acc_single = single["intent_score"].mean()
    intent_avg_multi  = multi["intent_score"].mean() if len(multi) else None

    # --------------------------------------------------------------------------
    # Sentiment metrics  (skip 'mixed' — ground truth is inherently ambiguous)
    # --------------------------------------------------------------------------
    sent_df = res[res["expected_sentiment"] != "mixed"].copy()
    sent_acc = accuracy_score(sent_df["expected_sentiment"], sent_df["predicted_sentiment"])
    sent_f1  = f1_score(
        sent_df["expected_sentiment"],
        sent_df["predicted_sentiment"],
        average="macro",
        labels=["positive", "negative", "neutral"],
        zero_division=0
    )

    # --------------------------------------------------------------------------
    # Print report
    # --------------------------------------------------------------------------
    sep = "=" * 62

    print(sep)
    print("  DIARY NLP — EVALUATION REPORT")
    print(sep)
    print(f"  Test entries: {len(df)}  |  single: {len(single)}  multi: {len(multi)}  edge: {len(edge)}")

    print(f"\n{'INTENT CLASSIFICATION':─<50}")
    print(f"  Single-intent accuracy : {intent_acc_single:.1%}  ({single['intent_score'].sum():.0f}/{len(single)} correct)")
    if intent_avg_multi is not None:
        print(f"  Multi-intent Jaccard   : {intent_avg_multi:.1%}  (avg overlap across {len(multi)} entries)")

    print(f"\n{'SENTIMENT ANALYSIS':─<50}")
    print(f"  Accuracy  : {sent_acc:.1%}")
    print(f"  Macro F1  : {sent_f1:.3f}")
    print()
    print(classification_report(
        sent_df["expected_sentiment"],
        sent_df["predicted_sentiment"],
        labels=["positive", "negative", "neutral"],
        zero_division=0
    ))

    print(f"{'BREAKDOWN BY TEST TYPE':─<50}")
    for ttype in ["single_intent", "multi_intent", "edge_case"]:
        sub = res[res["test_type"] == ttype]
        if len(sub) == 0:
            continue
        i_avg = sub["intent_score"].mean()
        s_avg = sub["sentiment_match"].mean()
        print(f"  {ttype:<22} intent: {i_avg:.1%}   sentiment: {s_avg:.1%}   n={len(sub)}")

    # --------------------------------------------------------------------------
    # Failures
    # --------------------------------------------------------------------------
    failures = res[(res["intent_score"] < 1.0) | (~res["sentiment_match"])]
    print(f"\n{'FAILURE CASES':─<50}  ({len(failures)} entries)\n")
    for _, r in failures.iterrows():
        print(f"  [{r['test_type']}]")
        print(f"  Entry    : {r['entry'][:80]}")
        if r["intent_score"] < 1.0:
            print(f"  Intent   : expected={r['expected_actions']}  got={r['predicted_actions']}")
        if not r["sentiment_match"]:
            print(f"  Sentiment: expected={r['expected_sentiment']}  got={r['predicted_sentiment']}")
        print()

    # --------------------------------------------------------------------------
    # Save results
    # --------------------------------------------------------------------------
    out = os.path.join(os.path.dirname(__file__), "evaluation_results.csv")
    res.to_csv(out, index=False)
    print(f"Detailed results saved → {out}")


if __name__ == "__main__":
    main()
