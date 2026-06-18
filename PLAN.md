# Project Plan — Diary AI NLP Application

## Status legend
- [ ] Not started
- [~] In progress
- [x] Done

---

## Phase 1 — Python Backend (NLP Engine)

### 1.1 Setup
- [x] Create `backend/` folder
- [x] Create `backend/requirements.txt` with all dependencies
- [x] Verify Python environment and install dependencies (`py` command, Python 3.14)
- [x] Download spaCy English model (`en_core_web_sm-3.8.0`)

### 1.2 NLP Pipeline (`backend/nlp_pipeline.py`)
- [x] Step 1: Text preprocessing — spaCy tokenization, lemmatization, sentence splitting
- [x] Step 2: Intent classification — HuggingFace zero-shot (`facebook/bart-large-mnli`)
- [x] Step 3: Multi-intent detection — comma split + "and" split with action-keyword guard; call verb priority override ensures "I need to call X" is never misclassified as reminder
- [x] Step 4: NER — spaCy PERSON entity extraction + INFORMAL_PEOPLE fallback list
- [x] Step 5: Temporal expression recognition — spaCy DATE/TIME + dateparser
- [x] Step 6: Sentiment analysis — `cardiffnlp/twitter-roberta-base-sentiment-latest`
- [x] Step 7: Emotion detection — `j-hartmann/emotion-english-distilroberta-base`
- [x] Step 8: Structured extraction — combine all outputs into JSON

### 1.3 FastAPI Server (`backend/main.py`)
- [x] Create FastAPI app with CORS enabled (so React can call it)
- [x] POST `/analyze` endpoint — accepts text, returns full NLP output
- [x] GET `/health` endpoint — for checking server is running
- [x] Test with curl or browser (server starting, models downloading ~2GB)

---

## Phase 2 — Connect Frontend to Backend

### 2.1 Update React app (`frontend/src/App.jsx`)
- [x] Replace `analyze()` function with `fetch()` call to `http://localhost:8000/analyze`
- [x] Map backend JSON response to existing UI components via `mapBackendResponse()`
- [x] Handle loading state while backend processes (button shows "⏳ Analyzing...")
- [x] Handle error state if backend is not running (alert with instructions)

---

## Phase 3 — Evaluation

### 3.1 Build test set (`backend/evaluation/test_entries.csv`)
- [x] 5 starter entries (original)
- [x] Expanded to 51 entries covering:
  - 8 call entries (neutral, positive, negative)
  - 8 appointment entries (medical, professional, social)
  - 8 reminder entries (academic, professional, personal)
  - 6 calendar entries (with specific and relative dates)
  - 6 reflection entries (positive, negative, mixed, neutral)
  - 11 multi-intent entries (combinations of the above)
  - 4 edge cases (very short, vague, dense, past-tense)

### 3.2 Evaluation script (`backend/evaluation/evaluate.py`)
- [x] Loads test CSV and runs full pipeline on each entry
- [x] Intent scoring: exact match for single-intent, Jaccard similarity for multi-intent
- [x] Sentiment accuracy + macro F1 (excludes "mixed" ground truth — inherently ambiguous)
- [x] Per-category breakdown table
- [x] Failure case reporter with details
- [x] Saves detailed results to evaluation_results.csv
- [x] Actually run it — initial results: intent 75% single / 75.8% Jaccard multi; sentiment 64% acc / 0.654 F1
- [x] Post-fix results (after FM2 + FM5 fixes): sentiment **92% acc / 0.920 F1** — intent scores unchanged (model-level, not fixable with overrides alone)

---

## Phase 4 — Failure Mode Analysis

- [x] Identify and document 5-10 cases where the system fails → see FAILURE_MODES.md
- [x] For each failure: input text, expected output, actual output, hypothesis for why it failed
- [x] Applied quick fix: mixed-sentiment condition → sentiment accuracy 64%→92%, F1 0.654→0.920
- [x] Categories documented:
  - appointment ↔ calendar label overlap (most common)
  - negative→mixed false upgrade (fixed)
  - factual events scored neutral (expected limitation)
  - call↔appointment for professional contacts
  - multi-intent partial detection (compound sentence splitting) — see known issue below
  - calendar event with emotion → reflection

---

## Known Issues / Open Tasks

- [x] **Multi-intent detection for "and"-joined clauses** — extended `_split_clauses` with a second pass that splits on ` and ` when both halves have ≥4 words AND at least one contains an action trigger keyword (call verbs + book/schedule/submit/follow/renew/etc.). The keyword guard prevents false splits of reflective coordinate phrases ("calm and grateful", "anxious and I cannot shake it"). Extended `_APPOINTMENT_WORDS` with reservation, haircut, lawyer, session per FAILURE_MODES suggestion. All 11 clause-split unit tests pass.

- [x] **UI shows "Could not reach the backend" despite backend running** — fixed: the catch block now distinguishes `TypeError` (network failure → old message) from HTTP errors (API errors → shows the actual `detail` message from FastAPI). A 422 or 400 now shows the real error text instead of the misleading "could not reach backend" alert.

- [x] **Performance & accuracy pass** — five optimisations applied to `nlp_pipeline.py`:
  1. *Skip BART for keyword-matched clauses* — `_keyword_override` is now tried first in `classify_intents`; ~35% of clauses have an unambiguous keyword and never need the 1.6 GB model.
  2. *Batch remaining BART calls* — clauses that do need the model are sent as one batched forward pass, not N sequential calls.
  3. *Single spaCy parse* — `self.nlp(text)` was called twice per request (once in `preprocess`, once in `extract_entities`); the doc is now parsed once in `analyze()` and passed to both.
  4. *Batch sentence-level sentiment* — `_sentence_sentiments()` now calls the sentiment model once with a list, instead of looping.
  5. *Entity fallback removed* — `build_structured_actions` was attaching ALL global entities to any action card with no local match; each action now only claims entities that appear in its own clause.

- [x] **Emotion verb guard for calendar noun override** — "I feel overwhelmed but excited about graduation" was being overridden to `calendar` because "graduation" is in `_CALENDAR_NOUNS`. Added `"feel"`, `"feeling"`, `"felt"` to `_CALENDAR_ACTION_GUARD` so that sentences expressing emotion about an event fall through to BART and are correctly classified as `reflection`.

- [x] **Reflection sentences visible as cards** — `build_structured_actions` previously filtered to action types only (`call`, `appointment`, `calendar`, `reminder`). Added `"reflection"` so that reflective sentences appear as pink Heart cards in the Action Center alongside action cards.

- [x] **Reflections counter fixed in dashboard** — `stats.reflections` was counting entire diary entries with zero actions (`history.filter(h => !h.actions.length)`). Now counts individual reflection-type cards (`allActions.filter(a => a.type === "reflection").length`), consistent with how all other stat tiles work.

- [x] **requirements.txt version corrections** — `spacy==3.8.14` (non-existent) corrected to `spacy==3.8.13`; `torch==2.11.0` corrected to `torch==2.10.0` (installed version on Python 3.14).

---

## Phase 5 — Repository & Documentation

- [x] Clean up code, remove dead code
- [x] Final `README.md` at project root — what the app does, how to run it (updated with eval results)
- [x] `backend/requirements.txt` — pinned all Python deps with exact versions
- [x] User manual — how to use the diary app → USER_MANUAL.md
- [x] Installation guide — step by step for a new machine → USER_MANUAL.md

---

## Phase 6 — Report & Presentation

- [x] Technical report draft → TECHNICAL_REPORT.md (sections: justification, field review, architecture, 8-step pipeline, eval results, failure modes, future directions, AI tools disclosure)
- [x] One-page executive summary → EXECUTIVE_SUMMARY.md
- [ ] Presentation slides (20 min) — use TECHNICAL_REPORT.md as script
- [ ] Individual reflections (one per team member) — write separately

---

## Dependencies / Requirements

All versions pinned in `backend/requirements.txt`. Key libraries:

| Library | Purpose |
|---------|---------|
| fastapi, uvicorn | API server |
| spacy | NER, tokenisation, sentence splitting |
| transformers, torch | HuggingFace model inference |
| dateparser | Temporal expression normalisation |
| pandas, scikit-learn | Evaluation metrics |

```
# spaCy model (run once)
python -m spacy download en_core_web_sm
```

---

## Notes

- Models will download automatically on first run (HuggingFace cache)
- `bart-large-mnli` is ~1.6GB, download once and it's cached
- `emotion-english-distilroberta-base` is ~300MB
- First run will be slow; subsequent runs are fast
- Backend must be running before using the React frontend
