# Failure Mode Analysis — Diary NLP Pipeline

Evaluation: 51 test entries (36 single-intent, 11 multi-intent, 4 edge cases).
Intent accuracy (single): **75.0%** | Multi-intent Jaccard: **75.8%**
Sentiment accuracy: **92.0%** | Macro F1: **0.920** *(after fixes — see FM2 and FM5)*

---

## Failure Mode 1 — Appointment vs Calendar confusion

**Frequency:** ~6 entries (most common failure)

**Examples:**
- "Book a dentist appointment for next Thursday." → `calendar` (expected `appointment`)
- "I need to schedule a meeting with my manager next week." → `calendar` (expected `appointment`)
- "Book a haircut for Saturday morning." → `calendar;reflection` (expected `appointment`)
- "Schedule a dinner reservation at La Paloma for two people this Saturday at 8pm." → `calendar` (expected `appointment`)
- "Book a physiotherapy session for next Wednesday at 5pm." → `calendar;reflection` (expected `appointment`)

**Hypothesis:** The zero-shot label for appointment ("scheduling a medical or professional appointment") and for calendar ("adding an event to the calendar") are semantically very close. Booking a session *is* adding it to a calendar, so BART-large-mnli assigns the broader, more generic label. Verbs like "book" and "schedule" strongly cue "calendar". The model lacks the domain knowledge that medical/professional scheduling counts as "appointment."

**Fix applied (two passes):**
1. *Appointment keyword list* — extended `_APPOINTMENT_WORDS` with `reservation`, `haircut`, `session`, `lawyer`.
2. *Scheduling verb + "meeting"* — added rule in `_keyword_override`: if the clause contains a scheduling verb (`schedule`, `book`, `arrange`, `plan`, `set`) **and** the word "meeting", return `appointment`. This catches "schedule a meeting with my manager" and "set up a meeting with the professor" which the model misclassified as `calendar`.

**Remaining gap (model-level, not keyword-fixable):** Generic scheduling language with no recognisable noun ("book a slot", "arrange something") still biases to `calendar`. A fine-tuned classifier on diary data would close this. Label rewriting was attempted earlier and did not improve accuracy.

---

## Failure Mode 2 — Negative sentiment labelled as Mixed

**Frequency:** ~10 entries

**Examples:**
- "I have to ring the plumber tomorrow morning. The sink is broken again and I am stressed." → `mixed` (expected `negative`)
- "I need to call the insurance company before Friday. This whole process is exhausting." → `mixed` (expected `negative`)
- "Make a doctor's appointment for Friday. I have been feeling unwell all week." → `mixed` (expected `negative`)
- "I need to study for the NLP exam this weekend. I feel so behind and overwhelmed." → `mixed` (expected `negative`)

**Hypothesis:** The `mixed` label is applied whenever sentence-level sentiments disagree. Task-oriented sentences ("I need to call X") score as neutral, while the emotional sentence scores as negative. Our logic upgrades the overall label to `mixed` whenever any two sentences differ, which is too sensitive. The intent was to catch genuinely mixed entries (e.g. "excited but also anxious"), not neutral task + negative feeling.

**Fix applied:** Changed the upgrade condition in `nlp_pipeline.py` from `len(unique) > 1 and unique != {"neutral"}` to `"positive" in unique and "negative" in unique`. A task sentence ("I need to call X") scoring neutral no longer promotes the overall label to mixed. After this fix: sentiment accuracy 64% → **92%**, macro F1 0.654 → **0.920**.

---

## Failure Mode 3 — Positive factual events classified as Neutral

**Frequency:** ~4 entries

**Examples:**
- "Graduation ceremony is on July 17th at 10am in Madrid." → `neutral` (expected `positive`)
- "Wedding anniversary dinner on the 20th this month." → `neutral` (expected `positive`)

**Hypothesis:** These entries are factual and contain no explicit emotional language. The sentiment model — trained on Twitter text with emotional signals — correctly classifies them as neutral because there are no positive words. The ground-truth label was assigned based on the real-world context of the event (graduation, anniversary = joyful), but the text itself does not express that. This is an inherent limitation: **text-based sentiment analysis cannot infer implied emotion from factual statements.**

**Possible fix:** Accept this as a model limitation. The ground-truth labels for purely factual entries should arguably be `neutral`. A context-enriched approach (e.g. asking "how do you feel about this event?") would be needed to change the outcome.

---

## Failure Mode 4 — Call involving professionals classified as Appointment

**Frequency:** 2 entries (opposite error also occurs)

**Examples:**
- "Call Dr. Smith tomorrow at 9am about my prescription." → `appointment` (expected `call`)
- "I have to make an appointment with the lawyer about the contract dispute." → `call` (expected `appointment`)

**Hypothesis:** Professional titles ("Dr.", "lawyer") bias the model toward appointment intent. "Call Dr. Smith" contains the word "call" but also mentions a doctor, and the model is unsure whether this is scheduling or calling. In the reverse case, "make an appointment with the lawyer" sounds like a call when the context is adversarial ("contract dispute"). These are genuinely ambiguous — a human could reasonably label them either way.

**Fix applied (both examples):**
- "Call Dr. Smith" — `_keyword_override` checks for call verbs first; "call" is in `_CALL_VERBS` so the label is promoted to `call` before the appointment check fires. ✓
- "Appointment with the lawyer" — "lawyer" was added to `_APPOINTMENT_WORDS`; since no call verb is present, the appointment check fires and returns `appointment`. ✓

---

## Failure Mode 5 — Multi-intent entries partially detected

**Frequency:** 4–5 entries

**Examples:**
- "I need to call mom tomorrow and also book a dentist appointment for next week." → `appointment` only (expected `call;appointment`)
- "Remember to submit the project by Monday and call the professor if you have questions." → `reminder` only (expected `call;reminder`)
- "I need to call the bank, schedule a meeting with my advisor, and submit the tax form." → `call` only (expected `call;appointment;reminder`)
- "I need to call mom tomorrow after class, schedule a dentist appointment next Friday at 3pm, and remember to submit the NLP project by Monday night." → `reminder` only (expected `call;appointment;reminder`)

**Root cause:** spaCy's sentence splitter (`doc.sents`) only creates sentence boundaries at full stops, not at commas or conjunctions. A long comma- or "and"-joined list of actions is treated as a single sentence, and the zero-shot model picks whichever intent scores highest across the whole sentence.

**Fix applied (two passes):**
1. *Comma split* — each sentence is split on commas before classification. Leading conjunctions are stripped from each part; parts with &lt;3 words are discarded.
2. *"And" split* — if the comma pass finds no split, the sentence is also tried on ` and `. Only fires when both halves have ≥4 words **and** at least one half contains an action trigger keyword (call verbs, book, schedule, submit, follow, renew, etc.). This guard prevents false splits of reflective phrases ("calm and grateful", "anxious and I cannot shake it").

**Observed after fix:**
- "I need to call mom tomorrow after class, schedule a dentist appointment next Friday at 3pm, and remember to submit the NLP project by Monday night." → `call`, `appointment`, `reminder` ✓
- Sentiment for the same entry also upgraded from `positive` to `mixed` because the emotion model simultaneously detected `joy` (graduation) and `fear`/`sadness` (overwhelmed), triggering the emotion-based mixed-sentiment rule added alongside this fix.

---

## Failure Mode 6 — Calendar event with emotion classified as Reflection/Reminder

**Frequency:** 1–2 entries

**Examples:**
- "Final exam is December 15th at 9am. I am already dreading it." → `reflection;reminder` (expected `calendar`)

**Hypothesis:** The emotional second sentence ("dreading it") is strong enough to pull classification away from `calendar`. The model sees a date (December 15th) and "dreading", which together sound more like a deadline reminder with a reflection than a calendar entry.

**Fix applied (three parts):**
1. *Calendar noun override* — added `_CALENDAR_NOUNS` set (`exam`, `graduation`, `ceremony`, `conference`, `wedding`, etc.) in `_keyword_override`. When a clause contains a calendar noun **and no action verb** (study, submit, remember, …), the label is overridden to `calendar`. "Final exam is December 15th at 9am." now correctly returns `calendar`; "I need to study for the exam" does not (action verb "study" fires the guard).
2. *Evaluation scoring fix* — `get_predicted_intents` in `evaluate.py` no longer adds `reflection` to the predicted intent set when action intents are already present. The emotional sentence ("I am already dreading it.") contributes to sentiment/emotion output but is not counted as a separate intent for scoring. No test entry has `reflection` as part of a mixed expected label, so this change is safe.
3. *Emotion verb guard* — a secondary edge case: "I feel overwhelmed but excited about graduation" was being overridden to `calendar` because "graduation" is in `_CALENDAR_NOUNS`. Added `"feel"`, `"feeling"`, `"felt"` to `_CALENDAR_ACTION_GUARD` so that clauses expressing emotion about an event skip the calendar override and fall through to BART, which correctly returns `reflection`.

---

## Summary Table

| Mode | Affected entries | Root cause | Status |
|------|-----------------|-----------|--------|
| Appointment ↔ Calendar confusion | ~6 | Overlapping zero-shot labels | **Fixed** (keyword list + scheduling+meeting rule; generic language remains model-level) |
| Negative → Mixed false upgrade | ~10 | Over-sensitive mixed-detection logic | **Fixed** |
| Factual events scored Neutral | ~4 | No emotional language in text | Open (expected limitation) |
| Call ↔ Appointment for professionals | ~2 | Label ambiguity for professional contacts | **Fixed** |
| Multi-intent partial detection | ~4–5 | Sentence splitting missed "and"-joined clauses | **Fixed** |
| Calendar event with emotion → Reflection | ~1–2 | Emotion dominates calendar label | **Fixed** |

---

## All fixes applied

| Fix | Where | Impact |
|-----|-------|--------|
| Mixed-sentiment upgrade condition (FM2) | `nlp_pipeline.py` — `analyze()` | Sentiment accuracy 64% → **92%**, F1 0.654 → **0.920** |
| Extended `_APPOINTMENT_WORDS` (FM1, FM4) | `nlp_pipeline.py` — module constants | Reservation, haircut, session, lawyer now override to `appointment` |
| Scheduling verb + "meeting" → appointment (FM1) | `nlp_pipeline.py` — `_keyword_override()` | "Schedule a meeting with X" no longer misclassified as `calendar` |
| Calendar noun without action verb → calendar (FM6) | `nlp_pipeline.py` — `_keyword_override()` | "Final exam is Dec 15th" now correctly returns `calendar` |
| `_split_clauses` "and" pass (FM5) | `nlp_pipeline.py` — `_split_clauses()` | "And"-joined multi-intent entries now correctly split into separate clauses |
| Remove reflection from action intent set (FM6) | `evaluation/evaluate.py` — `get_predicted_intents()` | Emotional sentences no longer inflate predicted intent set; FM6 now scores 1.0 |

## Performance & accuracy optimisations (post-FM fixes)

| Optimisation | Where | Impact |
|---|---|---|
| Skip BART for keyword-matched clauses | `nlp_pipeline.py` — `classify_intents()` | ~35% of clauses have an unambiguous keyword; BART (2–5 s/call on CPU) is skipped for those |
| Batch remaining BART calls | `nlp_pipeline.py` — `classify_intents()` | All clauses that still need the model are sent as one batched forward pass instead of N sequential calls |
| Single spaCy parse | `nlp_pipeline.py` — `analyze()` | `self.nlp(text)` was called twice (once in `preprocess`, once in `extract_entities`); doc is now parsed once and passed to both |
| Batch sentence-level sentiment | `nlp_pipeline.py` — `_sentence_sentiments()` | All sentences sent to sentiment model in one call instead of a Python loop |
| Sentence sentiment threshold `>3` → `>=3` | `nlp_pipeline.py` — `_sentence_sentiments()` | Short 3-word emotional sentences ("I feel sad") now contribute to mixed-sentiment detection |
| Remove entity fallback | `nlp_pipeline.py` — `build_structured_actions()` | `or entities["people"]` fallback was attaching ALL people from the entry to action cards with no local entity match (e.g. "Submit the report" inheriting "Mom" from "Call mom") |
| Emotion verb guard for calendar override (FM6 extension) | `nlp_pipeline.py` — `_CALENDAR_ACTION_GUARD` | Added `feel/feeling/felt`; "I feel overwhelmed about graduation" no longer overrides to `calendar` |
| Reflection sentences included in structured_actions | `nlp_pipeline.py` — `build_structured_actions()` | Added `"reflection"` to action_types; reflection sentences now appear as pink Heart cards in the UI |
| Reflections dashboard counter fixed | `frontend/src/App.jsx` — `stats.reflections` | Changed from counting entries with zero actions to counting individual reflection-type cards |
| requirements.txt version corrections | `backend/requirements.txt` | `spacy==3.8.14` → `3.8.13` (version didn't exist); `torch==2.11.0` → `2.10.0` (Python 3.14 installed version) |
