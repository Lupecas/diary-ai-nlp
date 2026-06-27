# Technical Report
## Diary AI — An NLP-Powered Diary Assistant

**Course:** Natural Language Processing
**Institution:** IE University — Master in Business Analytics & Data Science (Part-Time)
**Professor:** Angel Castellanos Gonzalez
**Assignment:** Option 1 — Application Development (40% of grade)

---

## 1. Justification of Need

Digital diaries and journaling apps have grown in popularity, but most remain passive — they store what you write without helping you act on it. A recurring challenge for busy people is that a single diary entry may contain several latent action items (a call to make, an appointment to book, a deadline to remember) mixed with personal reflection. Identifying and organizing these items manually adds cognitive load.

The proposed system addresses this by running a free-text diary entry through an automated NLP pipeline that extracts structured information: who to contact, when, and what the emotional context is. The result is a personal productivity assistant that lives in a familiar journaling interface.

**Market context:** Existing tools such as Notion AI, Day One, and Reflectly offer text editing, mood tracking, and basic reminders. None uses a full NLP pipeline to extract multiple intent types, temporal expressions, and emotions simultaneously from a single piece of free-form text. Our application combines all three layers in one open system.

---

## 2. Field Review

The dominant NLP approaches in commercial journaling tools fall into two categories: single-call LLM inference (Notion AI, ChatGPT integrations) and rule/keyword-based affect detection (Reflectly, Journey). The former produces non-reproducible outputs and cannot be evaluated per component; the latter fails on implicit or mixed emotional states, which are common in first-person diary text.

Privacy constraints add a further architectural consideration. Consumer journaling apps processing intimate personal text under GDPR/CCPA face increasing pressure to minimise data exfiltration, which favours on-device or locally-hosted inference over cloud API calls. A pipeline of open-weight models running locally addresses this directly.

The technical gap this system targets is the absence of a multi-intent, dual-affect extraction pipeline that is simultaneously evaluable, reproducible, and privacy-preserving. Existing solutions handle at most one of these dimensions at a time.

| Application | Strengths | Gaps |
|-------------|-----------|------|
| **Notion AI** | Rich editing, GPT-based summaries | No structured action extraction, no emotion analysis |
| **Day One** | Clean journaling UX, mood tagging | Manual tagging only, no NLP |
| **Reflectly** | Emotion prompts, habit tracking | Keyword-based, not NLP-driven |
| **Google Keep** | Reminder extraction from text | Single intent only, no sentiment/emotion |
| **Todoist AI** | Task creation from natural language | Task-focused, no diary/reflection dimension |

Our approach uniquely combines **intent classification, NER, temporal parsing, sentiment analysis, and emotion detection** in a single pass — a pipeline that covers the full spectrum from actionable planning to emotional insight.

---

## 3. System Architecture

```
User (browser)
    │
    ▼
React + Tailwind frontend  (port 5173)
    │  POST /analyze  { "text": "..." }
    ▼
FastAPI server             (port 8000)
    │
    ▼
DiaryNLPPipeline
    ├── spaCy en_core_web_sm        (preprocessing, NER, tokenisation)
    ├── facebook/bart-large-mnli    (zero-shot intent classification)
    ├── cardiffnlp/twitter-roberta  (sentiment analysis)
    └── j-hartmann/emotion-distilroberta (emotion detection)
    │
    ▼
JSON response → React updates dashboard
```

**Design decisions:**

- **FastAPI over Flask:** automatic OpenAPI documentation, async support, Pydantic validation out of the box.
- **spaCy for NER and preprocessing** rather than NLTK: spaCy offers faster inference, a modern API, and state-of-the-art NER in the small `en_core_web_sm` model.
- **Zero-shot classification** for intent: avoids the need for a labelled training corpus, which would be impractical to collect for a course project. BART-large-mnli generalises well with carefully worded label descriptions.
- **Sentence-level intent classification:** each sentence is classified independently, enabling multi-intent detection (e.g. "call mom and book dentist" → two intents) without any special multi-label logic.
- **Separate sentiment and emotion models:** sentiment captures valence (positive/negative/neutral), while emotion captures type (joy/sadness/anger/fear). These two dimensions are complementary and inform different parts of the UI.

---

## 4. NLP Pipeline

### Step 1 — Text Preprocessing

Library: **spaCy** (`en_core_web_sm`)

The input text is passed through the spaCy `nlp()` pipeline, which produces:
- **Sentences** — used to split the entry for per-sentence intent classification.
- **Tokens and lemmas** — normalised word forms enable entity lookup.
- **POS tags** — returned for inspection; not directly used in downstream steps.

### Step 2 & 3 — Intent Classification and Multi-intent Detection

Library: **HuggingFace Transformers**, model: `facebook/bart-large-mnli`

Each sentence (at least 3 words) is classified against five labels using zero-shot classification:

| Label (natural language) | Mapped display label |
|--------------------------|---------------------|
| "making a phone call or contacting someone" | `call` |
| "scheduling a medical or professional appointment" | `appointment` |
| "adding an event to the calendar" | `calendar` |
| "setting a reminder or deadline" | `reminder` |
| "personal reflection or feelings about the day" | `reflection` |

Because classification is run per clause, a single diary entry can produce multiple intents. Before classifying, each spaCy sentence is passed through `_split_clauses()`, which splits on commas and strips leading conjunctions ("and", "or", "but"). This handles compound entries such as "call mom, schedule dentist, and remember to submit" — which spaCy's dependency-based sentence splitter keeps as a single sentence but which contains three distinct intents. Without this step, the model picks the highest-scoring intent for the whole sentence and the other actions are lost. The top-scoring label and all scores are stored for each clause.

### Step 4 — Named Entity Recognition

Library: **spaCy**

The spaCy NER component extracts:
- **PERSON** entities (formal names)
- **DATE** / **TIME** entities (used in Step 5)
- **GPE / LOC / FAC** entities (locations, for calendar context)

A hardcoded fallback list (`INFORMAL_PEOPLE`) catches common informal references that spaCy misses: "mom", "dad", "boss", "dentist", etc. These are checked against lowercase text and added only if not already captured.

### Step 5 — Temporal Expression Recognition

Libraries: **spaCy** (DATE/TIME entities) + **dateparser**

All DATE and TIME strings extracted in Step 4 are passed to `dateparser.parse()` with `PREFER_DATES_FROM: future`, converting relative expressions ("tomorrow", "next Friday") to ISO 8601 datetime strings. Both the original string and the parsed date are returned.

### Step 6 — Sentiment Analysis

Library: **HuggingFace Transformers**, model: `cardiffnlp/twitter-roberta-base-sentiment-latest`

The full entry text is classified as `positive`, `negative`, or `neutral`. Two upgrade rules promote the label to `mixed`:

1. **Sentence-level polarity conflict** — if at least one sentence scores positive and at least one scores negative (not just neutral), the entry is marked mixed.
2. **Emotion-level conflict** — if the top three emotion labels include both a positive emotion (`joy`, `surprise`) and a negative emotion (`anger`, `disgust`, `fear`, `sadness`), the entry is also marked mixed. This catches entries like "I feel overwhelmed but excited about graduation" where the full-text sentiment model returns `positive` (excitement dominates), but the emotion model correctly detects both `joy` and `fear`.

### Step 7 — Emotion Detection

Library: **HuggingFace Transformers**, model: `j-hartmann/emotion-english-distilroberta-base`

Returns scores for seven emotion classes: `joy`, `sadness`, `anger`, `fear`, `disgust`, `surprise`, `neutral`. All seven scores are sorted and returned; the frontend displays the top three.

### Step 8 — Structured Extraction

Action intents (`call`, `appointment`, `calendar`, `reminder`) are matched with the entities extracted from the same sentence. People, dates, and times are linked to each action item. Reflection intents contribute to sentiment and emotion output but do not produce action items.

---

## 5. Evaluation

### Methodology

- 51 labelled test entries (36 single-intent, 11 multi-intent, 4 edge cases)
- **Intent scoring:**
  - Single-intent: 1.0 if predicted set contains the expected label
  - Multi-intent: Jaccard similarity between expected and predicted label sets
- **Sentiment scoring:**
  - Accuracy and macro F1 across positive/negative/neutral (entries labelled "mixed" excluded as inherently ambiguous ground truth)
- Evaluation script: `backend/evaluation/evaluate.py`

### Results

| Metric | Score |
|--------|-------|
| Single-intent accuracy | **75.0%** (27/36) |
| Multi-intent Jaccard similarity | **75.8%** |
| Sentiment accuracy | **92.0%** |
| Sentiment macro F1 | **0.920** |

**Per-type breakdown:**

| Test type | Intent score | Sentiment score | n |
|-----------|-------------|----------------|---|
| single_intent | 75.0% | 86.1% | 36 |
| multi_intent | 75.8% | 100.0% | 11 |
| edge_case | 66.7% | 100.0% | 4 |

**Sentiment classification report (positive/negative/neutral):**

| Class | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| positive | 1.00 | 0.93 | 0.96 |
| negative | 1.00 | 0.79 | 0.88 |
| neutral | 0.90 | 1.00 | 0.95 |

---

## 6. Failure Mode Analysis

See `FAILURE_MODES.md` for full detail. Summary:

| Failure mode | Root cause | Status |
|-------------|-----------|--------|
| Appointment booked as Calendar (~6 entries) | Zero-shot labels too semantically similar | Open |
| Multi-intent partial detection (~4–5 entries) | Compound sentences not split before classification | **Partial** — clause splitting implemented; model still misclassifies call clauses as reminder |
| Mixed sentiment not detected for conflicted emotions | Sentence-level model dominated by strongest signal | **Fixed** |
| Calls to doctors classified as Appointments (~2 entries) | Professional titles bias intent | Open |
| Factual positive events scored Neutral (~4 entries) | Expected limitation — no emotional language | Open |

Two fixes applied during live testing:
1. **Mixed-sentiment upgrade condition** — changed to require both positive and negative signals (sentence-level or emotion-level). Raised sentiment accuracy from 64% to 92% and macro F1 from 0.654 to 0.920.
2. **Compound clause splitting** — added `_split_clauses()` to split long comma-separated sentences into individual clauses before intent classification, fixing multi-intent detection for list-style entries.

---

## 7. Future Directions

1. **Fine-tuned intent classifier** — a small labelled corpus (~500 diary entries) would enable fine-tuning a smaller model (DistilBERT) for intent, likely closing the appointment/calendar confusion.
2. **Better intent model for multi-intent entries** — comma-based clause splitting is implemented (`_split_clauses`) but `facebook/bart-large-mnli` still misclassifies call clauses as reminder when phrased as "I need to call X tomorrow". Fine-tuning a smaller model (e.g. DistilBERT) on labelled diary clauses would resolve this.
3. **Contextual sentiment** — incorporating the topic of the entry (graduation vs. dentist visit) into the sentiment signal using a knowledge graph or retrieval step.
4. **Calendar and contact integration** — connect confirmed action items to Google Calendar and contacts via OAuth, making the app genuinely actionable.
5. **Multilingual support** — spaCy and most HuggingFace models have multilingual variants; the pipeline architecture already supports swapping models.

---

## 8. Use of AI Tools

Claude (Anthropic) was used to assist with:
- Drafting and iterating on the FastAPI backend code (`main.py`, `nlp_pipeline.py`)
- Designing the 50-entry test set (`test_entries.csv`)
- Writing the evaluation script (`evaluate.py`)
- Debugging dependency issues on Windows (SSL certificate workaround for HuggingFace downloads)
- Identifying and fixing the mixed-sentiment false-upgrade bug
- Identifying and fixing multi-intent partial detection through live testing: the entry "I need to call mom tomorrow after class, schedule a dentist appointment next Friday at 3pm, and remember to submit the NLP project by Monday night" produced only one intent (`reminder`) because spaCy's sentence splitter treats the whole comma-separated clause list as a single sentence. Fix: added `_split_clauses()` to split on commas before classification
- Identifying and fixing the emotion-based mixed-sentiment gap: the same entry returned `positive` sentiment despite containing "overwhelmed", because the full-text sentiment model was dominated by "excited about graduation". Fix: added a second upgrade rule that checks the emotion model output for simultaneous positive and negative signals
- Fixing a frontend duplicate-entry bug: re-submitting the same diary text appended a new entry to history on every click. Fix: the app now replaces the existing entry for that text instead of duplicating it

All generated code was reviewed, tested, and modified by the team. The NLP architecture decisions — choice of models, intent labels, multi-intent strategy, and evaluation methodology — were made by the team and validated against course materials.

Claude was used as a productive coding assistant, not as a substitute for understanding the underlying NLP concepts being applied.

---

## Appendix — Running the system

See `README.md` for quick-start commands and `USER_MANUAL.md` for full installation and usage instructions.

Repository structure:

```
nlp/
├── README.md              quick start
├── USER_MANUAL.md         full installation + usage guide
├── FAILURE_MODES.md       6 documented failure cases with hypotheses
├── TECHNICAL_REPORT.md    this document
├── frontend/              React + Tailwind UI
│   └── src/App.jsx
└── backend/
    ├── main.py            FastAPI server
    ├── nlp_pipeline.py    8-step NLP pipeline
    ├── requirements.txt   pinned Python dependencies
    └── evaluation/
        ├── test_entries.csv   51 labelled entries
        ├── evaluate.py        evaluation script
        └── evaluation_results.csv  last run results
```
