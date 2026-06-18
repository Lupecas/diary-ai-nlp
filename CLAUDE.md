# NLP Group Assignment — Claude Context

## What this project is

IE University Master in Business Analytics & Data Science (Part-Time)
Course: Natural Language Processing — Professor Angel Castellanos Gonzalez
Assignment: Option 1 — Application Development (40% of grade, group presentation)

The application is an **AI-powered diary assistant** that reads a diary entry and extracts
structured information from it using real NLP models.

## Key decisions already made

- **Frontend:** React + Tailwind CSS (code in `frontend/`)
- **Backend:** Python + FastAPI (built in `backend/`)
- **NLP libraries:** spaCy + HuggingFace Transformers
- **No:** Streamlit (group wants to keep React for aesthetics)
- **No:** keyword matching / word lists (App.jsx already calls the real NLP backend)

## Project structure

```
nlp/
├── CLAUDE.md                    ← this file
├── PLAN.md                      ← implementation plan and progress tracker
├── .gitignore
├── instructions/                ← assignment PDFs
│   ├── Group_Assignment (2).pdf
│   └── SyllabusPDF_*.pdf
├── frontend/                    ← React + Tailwind app
│   ├── src/
│   │   ├── App.jsx              ← main app, calls backend at /analyze
│   │   ├── main.jsx
│   │   └── index.css
│   ├── package.json
│   ├── index.html
│   └── README.md
└── backend/                     ← Python FastAPI + NLP
    ├── main.py                  ← FastAPI server
    ├── nlp_pipeline.py          ← all NLP logic (8 steps)
    ├── requirements.txt
    └── evaluation/
        ├── test_entries.csv     ← 50 test cases
        └── evaluate.py          ← accuracy + F1 report
```

## The NLP pipeline (8 steps)

Each diary entry goes through this pipeline in `nlp_pipeline.py`:

1. **Text preprocessing** — spaCy: tokenize, lemmatize, sentence split
2. **Intent classification** — HuggingFace zero-shot (`facebook/bart-large-mnli`): call / appointment / reminder / calendar / reflection
3. **Multi-intent detection** — split into sentences first (spaCy), then classify each sentence independently
4. **Named Entity Recognition** — spaCy built-in NER: extract PERSON entities (mom, dentist, team)
5. **Temporal expression recognition** — spaCy DATE/TIME entities + `dateparser` for normalization
6. **Sentiment analysis** — HuggingFace `cardiffnlp/twitter-roberta-base-sentiment-latest`: positive / negative / neutral / mixed
7. **Emotion detection** — HuggingFace `j-hartmann/emotion-english-distilroberta-base`: joy, sadness, anger, fear, disgust, surprise, neutral
8. **Structured extraction** — combine all outputs into a clean JSON response

## API contract

The React frontend will POST to `http://localhost:8000/analyze`:

**Request:**
```json
{ "text": "I need to call mom tomorrow and I feel excited about graduation." }
```

**Response:**
```json
{
  "sentences": [...],
  "intents": [{ "sentence": "...", "label": "call", "score": 0.94 }],
  "entities": { "people": ["mom"], "dates": ["tomorrow"] },
  "sentiment": { "label": "positive", "score": 0.87 },
  "emotions": [{ "label": "joy", "score": 0.76 }],
  "structured": { "intent": "call", "person": "mom", "date": "tomorrow", "emotion": "joy" }
}
```

## What the React app needs changed

`frontend/src/App.jsx` — already updated:
- Old `analyze()` keyword-matching function replaced with `fetch('http://localhost:8000/analyze')`
- `mapBackendResponse()` maps Python API output to the UI format
- Loading state on the Analyze button

## Assignment deliverables (Option 1)

- [ ] Functional system (working demo)
- [ ] Custom evaluation — 30-50 test cases, accuracy + F1 scores
- [ ] Failure mode analysis — 5-10 documented failure cases with hypotheses
- [ ] Reproducible repository — clean README + requirements.txt
- [ ] User manual + installation guide
- [ ] Technical report (PDF)
- [ ] One-page executive summary
- [ ] Slides for 20-min presentation

## Course context (syllabus)

- Session 3: tokenization, POS tagging, NER, dependency parsing → spaCy
- Session 7-8: text classification, RNNs, Transformers → HuggingFace
- Textbook: "NLP with Python" (Bird, Klein, Loper) + Jurafsky & Martin
- Professor has background in unsupervised dialog systems and industry NLP

## Running the project

**Backend** (run first — loads NLP models, takes ~30s):
```bash
cd backend
py -m pip install -r requirements.txt
py -m uvicorn main:app --reload
```

**Frontend** (in a second terminal):
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173

**Evaluation:**
```bash
cd backend
py evaluation/evaluate.py
```
