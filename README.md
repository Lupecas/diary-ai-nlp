# Diary AI — NLP-Powered Diary Assistant

Group project for the Natural Language Processing course.
IE University — Master in Business Analytics & Data Science.

## What it does

The application takes a free-text diary entry and runs it through an 8-step NLP pipeline to extract structured information:

1. **Text preprocessing** — tokenisation, lemmatisation, sentence splitting (spaCy)
2. **Intent classification** — detects whether each sentence is a call, appointment, reminder, calendar event, or personal reflection (zero-shot classification with `facebook/bart-large-mnli`)
3. **Multi-intent detection** — each sentence is classified independently, so a single entry can contain multiple intents
4. **Named entity recognition** — extracts people mentioned (spaCy NER + informal reference fallback)
5. **Temporal expression recognition** — extracts and normalises date and time references (spaCy + dateparser)
6. **Sentiment analysis** — classifies the overall entry as positive, negative, neutral, or mixed (`cardiffnlp/twitter-roberta-base-sentiment-latest`)
7. **Emotion detection** — identifies deeper emotions such as joy, stress, anxiety, or sadness (`j-hartmann/emotion-english-distilroberta-base`)
8. **Structured extraction** — combines all outputs into a clean JSON response linking each action to its people, dates, and times

## Architecture

```
frontend/   (React + Tailwind)
    ↓  POST /analyze
backend/    (FastAPI + spaCy + HuggingFace Transformers)
    └── evaluation/   (50-entry test set + evaluation script)
```

## Installation

### Backend (Python)

```bash
cd backend
py -m pip install -r requirements.txt
py -m spacy download en_core_web_sm
py -m uvicorn main:app --reload
```

The first run downloads the HuggingFace models (~2 GB). Subsequent runs load from cache and start in seconds.

### Frontend (Node)

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173

## Evaluation

```bash
cd backend
py evaluation/evaluate.py
```

Runs the full NLP pipeline against 51 labelled test entries and reports intent accuracy, sentiment accuracy, and macro F1.

**Results (after fixes):**

| Metric | Score |
|--------|-------|
| Single-intent accuracy | 75.0% |
| Multi-intent Jaccard | 75.8% |
| Sentiment accuracy | 92.0% |
| Sentiment macro F1 | 0.920 |

See `FAILURE_MODES.md` for documented failure cases and hypotheses.

## Project structure

```
nlp/
├── README.md              ← this file
├── CLAUDE.md              ← AI assistant context (read this first)
├── PLAN.md                ← implementation plan and open tasks
├── TECHNICAL_REPORT.md    ← full technical report
├── EXECUTIVE_SUMMARY.md   ← one-page summary
├── FAILURE_MODES.md       ← documented failure cases and hypotheses
├── USER_MANUAL.md         ← installation guide and usage instructions
├── instructions/          ← assignment brief and syllabus
├── frontend/              ← React + Tailwind UI
│   └── src/App.jsx
└── backend/
    ├── main.py            ← FastAPI server
    ├── nlp_pipeline.py    ← 8-step NLP pipeline
    ├── requirements.txt
    └── evaluation/
        ├── test_entries.csv
        └── evaluate.py
```

## Dependencies

| Layer    | Key libraries |
|----------|--------------|
| Backend  | FastAPI, spaCy, Transformers, dateparser |
| Models   | facebook/bart-large-mnli, cardiffnlp/twitter-roberta-base-sentiment-latest, j-hartmann/emotion-english-distilroberta-base |
| Frontend | React, Tailwind CSS, Recharts, Framer Motion |
