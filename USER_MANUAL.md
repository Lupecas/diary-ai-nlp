# User Manual — Diary AI

## What the app does

Diary AI reads a free-text diary entry and automatically extracts:

- **Actions** — calls, appointments, calendar events, and reminders hidden in the text
- **People** — who is mentioned (names, informal references like "mom", "doctor")
- **Dates and times** — when things need to happen
- **Sentiment** — whether the entry feels positive, negative, neutral, or mixed
- **Emotions** — deeper signals such as joy, sadness, fear, anger, or surprise

Results appear instantly in a dashboard showing an Action Center, Mood Trend chart, and Diary History.

---

## Installation Guide

### Requirements

| Component | Minimum version |
|-----------|----------------|
| Python | 3.10 or above |
| Node.js | 18 or above |
| npm | 9 or above |
| Disk space | ~3 GB (NLP model cache) |

### Step 1 — Clone or download the project

```bash
git clone <repo-url>
cd nlp
```

### Step 2 — Install Python backend

```bash
cd backend
py -m pip install -r requirements.txt
```

Then download the spaCy English model (one-time, ~12 MB):

```bash
py -m spacy download en_core_web_sm
```

### Step 3 — Start the backend server

```bash
py -m uvicorn main:app --reload
```

The first run downloads the HuggingFace models from the internet:
- `facebook/bart-large-mnli` (~1.6 GB)
- `cardiffnlp/twitter-roberta-base-sentiment-latest` (~500 MB)
- `j-hartmann/emotion-english-distilroberta-base` (~300 MB)

This takes a few minutes on first run. Models are cached in `~/.cache/huggingface/` and load in seconds on all subsequent runs.

When you see `All models ready.` and `Application startup complete.`, the server is ready on **http://localhost:8000**.

### Step 4 — Install and start the frontend

Open a **second terminal**:

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser.

---

## Using the app

### Analyzing an entry

1. Type or paste your diary entry in the text area. Example entries are pre-loaded — you can use them as-is or replace them.
2. Click **Analyze My Entry**.
3. The app sends the text to the backend, processes it through the 8-step NLP pipeline (2–10 seconds), and updates the dashboard.

### Reading the results

**Stats bar (top):** Shows the total count of calendar events, calls, appointments, reminders, and reflections across all entries analyzed in this session.

**Emotion & Sentiment panel (right):** Shows the overall sentiment of the most recent entry, a sentiment score bar, and a short reflection.

**Action Center:** Lists every action the AI detected. Each card shows:
- The intent type (call, appointment, calendar, reminder)
- A generated title
- The source sentence
- Detected people and time references
- Whether it was AI-detected or manually added
- Save / Edit / Delete controls

### Adding manual actions

Click **+ Add Call**, **+ Add Appointment**, etc. on the stats bar to open a form and create an action manually.

### Emoji and file attachments

- Click the **smiley face** icon to insert an emoji into your entry.
- Click the **paperclip** or **image** icon to attach files (names are stored locally; files are not uploaded anywhere).

### Exporting data

Click **Export JSON** in the Export & Notes panel to download all entries and actions as a JSON file.

### Clearing the session

Click **Clear everything** to reset the dashboard. This only affects your current browser session — nothing is stored on a server.

---

## Running the evaluation

To reproduce the evaluation results:

```bash
cd backend
py evaluation/evaluate.py
```

This runs all 51 test entries through the pipeline and prints a report. Results are also saved to `backend/evaluation/evaluation_results.csv`.

---

## Troubleshooting

**"Could not reach the backend" alert**
The Python server is not running or failed to start. Check the terminal where you ran `uvicorn` for error messages.

**Very slow first analysis**
The HuggingFace models are still downloading. Wait for `All models ready.` in the backend terminal.

**Intent always shows "calendar"**
This is a known model behaviour for booking/scheduling entries. See `FAILURE_MODES.md` for an explanation.

**Sentiment shows "neutral" for happy events**
If the entry is factual (e.g. "Graduation on July 5th") with no emotional language, the model correctly returns neutral. Add a sentence describing how you feel.
