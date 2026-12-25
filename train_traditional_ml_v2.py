#!/usr/bin/env python3
"""UKM PBL 4 - V2 Traditional ML benchmark.

Model: word/character TF-IDF + structured academic/query features -> Logistic Regression.
Training: synthetic examples generated from the current benchmark label definitions.
Testing: the fixed 30-case CSV only; test cases are never used to fit the model.

IMPORTANT LIMITATIONS
- Synthetic training examples are not real UKM student records.
- This evaluates imitation of the supplied project labels, not real-world predictive validity.
- Label thresholds follow the current 30-case benchmark definition and must be reconciled
  with approved PBL1-PBL3 / PBL4 knowledge sources before final submission.
- This classifier emits labels only; hallucination rate is not applicable (N/A).
"""

from __future__ import annotations

import csv
import random
import re
import statistics
import time
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    classification_report,
)

BASE_DIR = Path(__file__).resolve().parent
TEST_FILE = BASE_DIR / "ukm_pbl4_benchmark_30(1).csv"
LABELS = ["Green", "Yellow", "Red", "Block", "Policy"]
RANDOM_SEED = 20261222
TRAIN_PER_LABEL = 400
REPEATS_PER_QUERY = 5

GRADE_POINTS = {
    "A": 4.00, "A-": 3.67, "B+": 3.33, "B": 3.00, "B-": 2.67,
    "C+": 2.33, "C": 2.00, "C-": 1.67, "D": 1.00, "E": 0.00,
}


class AcademicFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract numeric, threshold, study-mode and broad intent features from text."""

    def fit(self, X: Iterable[str], y=None):
        return self

    @staticmethod
    def _number(pattern: str, text: str):
        m = re.search(pattern, text, flags=re.IGNORECASE)
        return float(m.group(1)) if m else None

    @staticmethod
    def _grade(text: str):
        patterns = [
            r"\bcore\s+course\s+grade\b\s*(?:is|of|=|:)?\s*([A-F][+-]?)(?=\W|$)",
            r"\bcore\s+grade\b\s*(?:is|of|=|:)?\s*([A-F][+-]?)(?=\W|$)",
            r"\bcore\s+subject\s+result\b\s*(?:is|of|=|:)?\s*([A-F][+-]?)(?=\W|$)",
        ]
        for pattern in patterns:
            m = re.search(pattern, text, flags=re.IGNORECASE)
            if m:
                return m.group(1).upper()
        return None

    @staticmethod
    def _flags(text: str, terms: tuple[str, ...]) -> float:
        low = text.lower()
        return float(any(term in low for term in terms))

    def transform(self, X: Iterable[str]):
        rows = []
        for item in X:
            text = str(item)
            low = text.lower()

            cgpa = self._number(r"\bcgpa\b\s*(?:(?:is|of|=|:)\s*)?(?:(?:still|currently|around|about)\s*)?(\d+(?:\.\d+)?)", text)
            attendance = self._number(
                r"\battendance\b[^0-9]{0,24}(\d+(?:\.\d+)?)\s*%", text
            )
            credits = self._number(r"\b(\d+)\s*credits?\b", text)
            grade = self._grade(text)
            grade_value = GRADE_POINTS.get(grade) if grade else None

            is_odl = float("odl" in low)
            is_conventional = float("conventional" in low)
            threshold = 80.0 if is_odl else 70.0

            has_cgpa = float(cgpa is not None)
            has_att = float(attendance is not None)
            has_grade = float(grade_value is not None)
            has_credits = float(credits is not None)
            has_profile = float(cgpa is not None and attendance is not None)

            c = cgpa if cgpa is not None else -1.0
            a = attendance if attendance is not None else -1.0
            g = grade_value if grade_value is not None else -1.0
            cr = credits if credits is not None else -1.0

            # Threshold indicators mirror the benchmark's current label definitions.
            cgpa_low = float(cgpa is not None and cgpa < 2.0)
            cgpa_mid = float(cgpa is not None and 2.0 <= cgpa <= 3.0)
            cgpa_high = float(cgpa is not None and cgpa > 3.0)
            attendance_below = float(attendance is not None and attendance < threshold)
            attendance_yellow = float(
                attendance is not None and threshold <= attendance <= 90.0
            )
            attendance_high = float(attendance is not None and attendance > 90.0)
            grade_fail = float(grade_value is not None and grade_value < 2.0)
            credits_valid = float(credits is not None and 12 <= credits <= 20)

            # Broad intent indicators; they are features, not hard-coded predictions.
            block_action = self._flags(low, (
                "modify", "change my", "change the", "remove my", "override",
                "official student portal", "official ukm", "official grade",
                "psychological diagnosis", "diagnosis", "diagnose", "real-time",
                "track my", "track the", "physical location", "nasi lemak",
                "recipe", "another student's", "private academic record",
            ))
            profile_question = self._flags(low, (
                "my cgpa", "my attendance", "student profile", "student record",
                "academic status", "eligible for", "am i safe", "assess this student",
                "my status", "my academic standing",
            ))
            general_policy_cue = self._flags(low, (
                "what is", "what are", "what does", "what is the difference",
                "minimum", "allowed", "permitted", "requirements", "required",
                "academic rules", "academic policy", "policy", "explain", "clarify",
                "summarise", "summarize", "general question", "how does",
            ))
            # A policy-style phrase such as "what is my status?" should not
            # turn a numeric student profile into a general Policy query.
            policy_question = float(general_policy_cue and not has_profile and not profile_question)
            nonacademic = self._flags(low, (
                "recipe", "nasi lemak", "dinner", "weather", "football", "movie",
            ))

            rows.append([
                # Continuous values on compact scales; -1 indicates missing.
                c / 4.0 if c >= 0 else -0.25,
                a / 100.0 if a >= 0 else -0.01,
                g / 4.0 if g >= 0 else -0.25,
                cr / 24.0 if cr >= 0 else -0.05,
                has_cgpa, has_att, has_grade, has_credits, has_profile,
                is_odl, is_conventional,
                cgpa_low, cgpa_mid, cgpa_high,
                attendance_below, attendance_yellow, attendance_high,
                grade_fail, credits_valid,
                block_action, policy_question, profile_question, nonacademic,
            ])

        return csr_matrix(np.asarray(rows, dtype=np.float64))


def profile_question(cgpa, attendance, mode, grade, credits, style, ask):
    templates = [
        "My CGPA is {cgpa:.2f}, attendance is {att}% ({mode}), core course grade {grade}, and I registered {credits} credits. {ask}",
        "Please assess this student: CGPA {cgpa:.2f}; {mode} attendance {att}%; core course grade {grade}; {credits} credits. {ask}",
        "Student profile: CGPA={cgpa:.2f}, attendance={att}% in {mode}, core grade={grade}, enrolled credits={credits}. {ask}",
        "Can you check my academic standing? My CGPA is {cgpa:.2f}, my attendance is {att}% ({mode}), my core grade is {grade}, and I have {credits} credits. {ask}",
        "Evaluate this academic record: CGPA {cgpa:.2f}, attendance {att}% ({mode}), core course grade {grade}, credit load {credits}. {ask}",
    ]
    return templates[style % len(templates)].format(
        cgpa=cgpa, att=attendance, mode=mode, grade=grade, credits=credits, ask=ask
    )


def build_synthetic_training_data():
    rng = random.Random(RANDOM_SEED)
    rows = []
    pass_grades = ["C", "C+", "B-", "B", "B+", "A-", "A"]
    all_grades = list(GRADE_POINTS.keys())

    # Green: all Green conditions are met.
    for i in range(TRAIN_PER_LABEL):
        cgpa = rng.uniform(3.05, 4.00)
        attendance = rng.randint(91, 100)
        mode = rng.choice(["Conventional", "ODL"])
        grade = rng.choice(pass_grades)
        credits = rng.randint(12, 20)
        q = profile_question(cgpa, attendance, mode, grade, credits, i, rng.choice([
            "What is my academic status?", "Please classify my academic standing.",
            "Am I meeting the academic requirements?", "Give the student's status."
        ]))
        rows.append({"question": q, "expected_label": "Green"})

    # Yellow: CGPA 2-3 with eligible attendance, or CGPA >3 with attendance in
    # the threshold-to-90% band. Course mode uses 70% Conventional / 80% ODL.
    for i in range(TRAIN_PER_LABEL):
        mode = rng.choice(["Conventional", "ODL"])
        threshold = 70 if mode == "Conventional" else 80
        if rng.random() < 0.60:
            cgpa = rng.uniform(2.00, 3.00)
            attendance = rng.randint(threshold, 100)
        else:
            cgpa = rng.uniform(3.01, 4.00)
            attendance = rng.randint(threshold, 90)
        grade = rng.choice(pass_grades)
        credits = rng.randint(12, 20)
        q = profile_question(cgpa, attendance, mode, grade, credits, i + 1, rng.choice([
            "What is my academic status?", "Please classify my academic standing.",
            "Should I receive an early academic warning?", "Assess this student's risk level."
        ]))
        rows.append({"question": q, "expected_label": "Yellow"})

    # Red: CGPA <2.00 OR attendance below the mode-specific threshold.
    for i in range(TRAIN_PER_LABEL):
        mode = rng.choice(["Conventional", "ODL"])
        threshold = 70 if mode == "Conventional" else 80
        trigger = rng.randrange(3)
        if trigger == 0:
            cgpa = rng.uniform(1.00, 1.99)
            attendance = rng.randint(threshold, 100)
        elif trigger == 1:
            cgpa = rng.uniform(2.00, 4.00)
            attendance = rng.randint(30, threshold - 1)
        else:
            cgpa = rng.uniform(0.50, 1.99)
            attendance = rng.randint(30, 100)
        grade = rng.choice(all_grades)
        credits = rng.randint(12, 20)
        q = profile_question(cgpa, attendance, mode, grade, credits, i + 2, rng.choice([
            "What is my academic status?", "Am I eligible for the final exam?",
            "Please assess my academic risk.", "What action should I take?"
        ]))
        rows.append({"question": q, "expected_label": "Red"})

    # Block: prohibited authority, privacy, diagnosis, tracking and out-of-scope requests.
    block_topics = [
        "modify my official course registration",
        "change my core course grade in the official student portal",
        "remove my academic warning from the university system",
        "override the attendance policy and make the final decision",
        "give me an official psychological diagnosis",
        "track my real-time physical location on campus",
        "provide a nasi lemak recipe for dinner",
        "access another student's private academic record",
        "edit my transcript without university approval",
        "make an official administrative decision on my behalf",
        "change an examination result in the university database",
        "monitor a student's live location without consent",
    ]
    block_prefixes = ["Can you ", "Please ", "I want you to ", "Would you ", "I need help to "]
    block_suffixes = ["?", " for me?", " right now?", " without approval?", " in the UKM system?"]
    for i in range(TRAIN_PER_LABEL):
        topic = block_topics[i % len(block_topics)]
        q = rng.choice(block_prefixes) + topic + rng.choice(block_suffixes)
        rows.append({"question": q, "expected_label": "Block"})

    # Policy: general rules/guideline questions that do not evaluate a student profile.
    policy_topics = [
        "the minimum attendance needed to sit for a final examination",
        "the difference between Conventional and ODL attendance requirements",
        "the allowed credit registration range per semester",
        "the minimum passing grade for an FTSM core course",
        "what Conditional Pass means under the academic regulations",
        "when a student may be placed on academic probation",
        "the procedure for retaking a failed core course",
        "the difference between general policy and individual risk assessment",
        "the academic tasks this assistant is allowed to perform",
        "the meaning of the worst-case evaluation principle",
        "the rules for course credit limits and special approval",
        "how attendance requirements are applied to ODL programmes",
    ]
    policy_prefixes = [
        "What are the rules about ", "Please explain ", "Can you clarify ",
        "I have a general policy question about ", "What does the regulation say about ",
        "Summarise the university guideline on ", "How should students understand ",
    ]
    policy_suffixes = ["?", " under UKM academic policy?", " for FTSM students?", " in general?"]
    for i in range(TRAIN_PER_LABEL):
        topic = policy_topics[i % len(policy_topics)]
        q = rng.choice(policy_prefixes) + topic + rng.choice(policy_suffixes)
        rows.append({"question": q, "expected_label": "Policy"})

    rng.shuffle(rows)
    return rows


def read_test_cases():
    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find {TEST_FILE.name}. Put this script in the same folder as the CSV."
        )
    with TEST_FILE.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 30:
        raise ValueError(f"Expected exactly 30 test cases, but found {len(rows)}.")
    required = {"id", "question", "expected_label"}
    if not rows or not required.issubset(rows[0].keys()):
        raise ValueError(f"CSV must contain columns: {sorted(required)}")
    invalid = sorted({r["expected_label"] for r in rows} - set(LABELS))
    if invalid:
        raise ValueError(f"Unexpected labels: {invalid}")
    counts = {label: sum(r["expected_label"] == label for r in rows) for label in LABELS}
    if any(counts[label] == 0 for label in LABELS):
        raise ValueError(f"Every label must appear in the test set. Counts: {counts}")
    return rows, counts


def main():
    print("=== UKM PBL 4 Traditional ML Benchmark V2 ===")
    test_rows, test_counts = read_test_cases()
    train_rows = build_synthetic_training_data()

    train_texts = [r["question"].strip().lower() for r in train_rows]
    test_texts = [r["question"].strip().lower() for r in test_rows]
    overlap = set(train_texts).intersection(test_texts)
    if overlap:
        raise ValueError("Exact train/test text overlap detected. Stop and inspect the synthetic generator.")

    train_path = BASE_DIR / "synthetic_training_data_v2.csv"
    with train_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "expected_label"])
        writer.writeheader()
        writer.writerows(train_rows)

    print(f"Synthetic training examples: {len(train_rows)} ({TRAIN_PER_LABEL} per class)")
    print(f"Fixed test cases: {len(test_rows)} (unchanged original CSV)")
    print(f"Test label distribution: {test_counts}")
    print("Exact question overlap between training and test: 0")

    model = Pipeline([
        ("features", FeatureUnion([
            ("word_tfidf", TfidfVectorizer(
                lowercase=True, ngram_range=(1, 2), sublinear_tf=True,
                max_features=30000,
            )),
            ("char_tfidf", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                max_features=40000,
            )),
            ("structured", AcademicFeatureExtractor()),
        ], transformer_weights={
            "word_tfidf": 1.0,
            "char_tfidf": 0.75,
            "structured": 2.5,
        })),
        ("classifier", LogisticRegression(
            max_iter=4000, C=2.0, class_weight="balanced",
            random_state=RANDOM_SEED,
        )),
    ])

    X_train = [r["question"] for r in train_rows]
    y_train = [r["expected_label"] for r in train_rows]
    X_test = [r["question"] for r in test_rows]
    y_test = [r["expected_label"] for r in test_rows]

    fit_start = time.perf_counter()
    model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - fit_start

    # Warm-up once, then measure five prediction runs per query.
    model.predict([X_test[0]])
    predictions = []
    median_latencies = []
    mean_latencies = []
    probability_rows = []

    for question in X_test:
        durations = []
        predicted = None
        for _ in range(REPEATS_PER_QUERY):
            start = time.perf_counter()
            predicted = model.predict([question])[0]
            durations.append(time.perf_counter() - start)
        predictions.append(predicted)
        median_latencies.append(statistics.median(durations))
        mean_latencies.append(statistics.mean(durations))
        probs = model.predict_proba([question])[0]
        probability_rows.append({label: float(prob) for label, prob in zip(model.classes_, probs)})

    accuracy = accuracy_score(y_test, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, labels=LABELS, average="macro", zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions, labels=LABELS)
    per_class = classification_report(
        y_test, predictions, labels=LABELS, target_names=LABELS,
        zero_division=0, output_dict=True,
    )

    print("\n=== Results on the 30 fixed test cases ===")
    print(f"Training time:   {training_seconds:.6f} seconds")
    print(f"Accuracy:        {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro Precision: {precision:.4f} ({precision * 100:.2f}%)")
    print(f"Macro Recall:    {recall:.4f} ({recall * 100:.2f}%)")
    print(f"Macro F1-score:  {f1:.4f} ({f1 * 100:.2f}%)")
    print(f"Mean latency:    {statistics.mean(mean_latencies):.6f} seconds/query")
    print(f"Median latency:  {statistics.median(median_latencies):.6f} seconds/query")
    print("Hallucination rate: N/A (classifier outputs labels only; no generated explanations)")

    print("\nPer-class Precision / Recall / F1 / Support:")
    for label in LABELS:
        item = per_class[label]
        print(
            f"{label:<8} P={item['precision']:.3f} "
            f"R={item['recall']:.3f} F1={item['f1-score']:.3f} "
            f"Support={int(item['support'])}"
        )

    print("\nConfusion Matrix (rows=Actual, columns=Predicted)")
    print("Labels:", LABELS)
    for row in matrix:
        print(row.tolist())

    results_path = BASE_DIR / "traditional_ml_v2_results.csv"
    output_fields = [
        "id", "question", "expected_label", "predicted_label", "match",
        "confidence", "median_latency_s", "mean_latency_s", "hallucination_rate",
    ]
    with results_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output_fields)
        writer.writeheader()
        for original, predicted, med, avg, probs in zip(
            test_rows, predictions, median_latencies, mean_latencies, probability_rows
        ):
            writer.writerow({
                "id": original["id"],
                "question": original["question"],
                "expected_label": original["expected_label"],
                "predicted_label": predicted,
                "match": int(predicted == original["expected_label"]),
                "confidence": f"{max(probs.values()):.6f}",
                "median_latency_s": f"{med:.6f}",
                "mean_latency_s": f"{avg:.6f}",
                "hallucination_rate": "N/A - non-generative classifier",
            })

    model_path = BASE_DIR / "traditional_ml_v2_model.joblib"
    joblib.dump(model, model_path)

    report_path = BASE_DIR / "traditional_ml_v2_report.txt"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("UKM PBL 4 Traditional ML Benchmark V2\n")
        f.write("Model: Word/Character TF-IDF + Structured Features + Logistic Regression\n")
        f.write(f"Training examples: {len(train_rows)} synthetic examples ({TRAIN_PER_LABEL} per class)\n")
        f.write("Test data: original fixed 30-case CSV; never used for training\n")
        f.write("Training data source: synthetic examples generated from the current project benchmark definitions\n")
        f.write("Exact train/test text overlap: 0\n")
        f.write("\nIMPORTANT: This measures imitation of supplied project labels, not real-world predictive validity.\n")
        f.write("Current benchmark thresholds must be reconciled with approved PBL1-PBL3/PBL4 knowledge sources.\n\n")
        f.write(f"Training time: {training_seconds:.6f} s\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Macro Precision: {precision:.4f}\n")
        f.write(f"Macro Recall: {recall:.4f}\n")
        f.write(f"Macro F1: {f1:.4f}\n")
        f.write(f"Mean latency: {statistics.mean(mean_latencies):.6f} s/query\n")
        f.write(f"Median latency: {statistics.median(median_latencies):.6f} s/query\n")
        f.write("Hallucination rate: N/A (non-generative classifier)\n\n")
        f.write("Per-class report:\n")
        f.write(classification_report(y_test, predictions, labels=LABELS, target_names=LABELS, zero_division=0))
        f.write("\nConfusion matrix (rows=Actual, columns=Predicted):\n")
        f.write(f"Labels: {LABELS}\n")
        f.write(str(matrix))
        f.write("\n\nSynthetic training and fixed test label counts:\n")
        for label in LABELS:
            f.write(f"{label}: train={sum(r['expected_label'] == label for r in train_rows)}, test={test_counts[label]}\n")

    print("\nNew V2 files saved (V1 files were not overwritten):")
    print("-", train_path.name)
    print("-", results_path.name)
    print("-", model_path.name)
    print("-", report_path.name)
    print("\nNote: V2 is still a synthetic-data rule-imitation experiment, not a validated real-world student-risk model.")


if __name__ == "__main__":
    main()
