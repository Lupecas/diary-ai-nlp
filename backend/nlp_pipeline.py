import os
import ssl

# Disable SSL verification for local dev on Windows (certificate chain issues).
# Must happen before httpx / huggingface_hub are imported.
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
ssl._create_default_https_context = ssl._create_unverified_context

import httpx

_orig_client       = httpx.Client.__init__
_orig_async_client = httpx.AsyncClient.__init__

def _client_no_ssl(self, *args, **kwargs):
    kwargs["verify"] = False
    _orig_client(self, *args, **kwargs)

def _async_client_no_ssl(self, *args, **kwargs):
    kwargs["verify"] = False
    _orig_async_client(self, *args, **kwargs)

httpx.Client.__init__      = _client_no_ssl
httpx.AsyncClient.__init__ = _async_client_no_ssl

import re
import spacy
import dateparser
from transformers import pipeline as hf_pipeline

INTENT_LABELS = [
    "The person wants to call or phone someone",
    "The person needs to schedule or attend a medical or professional appointment",
    "The person has an event, ceremony, or reservation to put in the calendar",
    "The person needs to remember to do a task or meet a deadline",
    "The person is expressing feelings or reflecting on their day"
]

INTENT_DISPLAY = {
    "The person wants to call or phone someone": "call",
    "The person needs to schedule or attend a medical or professional appointment": "appointment",
    "The person has an event, ceremony, or reservation to put in the calendar": "calendar",
    "The person needs to remember to do a task or meet a deadline": "reminder",
    "The person is expressing feelings or reflecting on their day": "reflection"
}

# Keyword sets for post-model intent override.
# The zero-shot model can be confused by temporal markers ("I need to... tomorrow")
# and scores "reminder" too aggressively. Explicit action verbs are unambiguous.
_CALL_VERBS = frozenset({"call", "phone", "ring", "text", "message", "contact", "email"})
_APPOINTMENT_WORDS = frozenset({
    "appointment", "dentist", "doctor", "physician",
    "therapist", "physiotherapy", "checkup", "optician",
    "reservation", "haircut", "lawyer", "session",
})

_SCHEDULING_VERBS = frozenset({"schedule", "book", "arrange", "plan", "set"})

# Event nouns that signal a calendar entry when stated without an action verb.
# Guard: if the speaker is *doing* something about the event (study, submit, remember…),
# it's a reminder, not a calendar entry.
_CALENDAR_NOUNS = frozenset({
    "ceremony", "graduation", "conference", "wedding",
    "concert", "anniversary", "festival", "offsite", "exam",
})
_CALENDAR_ACTION_GUARD = _CALL_VERBS | _SCHEDULING_VERBS | frozenset({
    "study", "submit", "remember", "prepare", "finish",
    "complete", "review", "write", "practice", "forget",
    # Emotion verbs — "I feel overwhelmed about graduation" is reflection, not calendar
    "feel", "feeling", "felt",
})

# Tokens that strongly signal an action clause; used to guard the " and " split
# so we don't split reflective coordinate phrases ("calm and grateful").
_AND_SPLIT_TRIGGERS = _CALL_VERBS | frozenset({
    "book", "schedule", "remember", "submit", "follow",
    "pay", "renew", "send", "register", "remind",
})

# Informal person references spaCy NER misses
INFORMAL_PEOPLE = [
    "mom", "dad", "sister", "brother", "grandma", "grandpa",
    "boss", "doctor", "dentist", "professor", "team", "friend"
]


class DiaryNLPPipeline:

    def __init__(self):
        print("Loading spaCy...")
        self.nlp = spacy.load("en_core_web_sm")

        print("Loading intent classifier (bart-large-mnli)...")
        self.intent_classifier = hf_pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli"
        )

        print("Loading sentiment model...")
        self.sentiment_model = hf_pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            truncation=True,
            max_length=512
        )

        print("Loading emotion model...")
        self.emotion_model = hf_pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,
            truncation=True,
            max_length=512
        )

        print("All models ready.")

    # ------------------------------------------------------------------
    # Step 1 — Text preprocessing
    # ------------------------------------------------------------------
    def preprocess(self, doc) -> dict:
        return {
            "sentences": [s.text.strip() for s in doc.sents],
            "tokens": [t.text for t in doc if not t.is_space],
            "lemmas": [t.lemma_ for t in doc if not t.is_space],
            "pos_tags": [(t.text, t.pos_) for t in doc if not t.is_space]
        }

    # ------------------------------------------------------------------
    # Steps 2 & 3 — Intent classification + multi-intent detection
    # Sentences are further split on commas/conjunctions so that a single
    # spaCy sentence like "call mom, schedule dentist, and submit project"
    # produces three separate intent classifications.
    #
    # Two-phase approach for speed:
    # 1. Apply keyword overrides first — skip BART entirely for clauses
    #    where the intent is unambiguous (call verbs, appointment words, etc.).
    # 2. Batch remaining clauses into a single BART forward pass.
    # ------------------------------------------------------------------
    def classify_intents(self, sentences: list) -> list:
        # Phase 1: collect all valid clauses; short-circuit keyword-matched ones
        clause_list = []  # (clause, keyword_label_or_None)
        for sentence in sentences:
            for clause in _split_clauses(sentence):
                if len(clause.split()) < 3:
                    continue
                keyword_label = _keyword_override(clause, None)
                clause_list.append((clause, keyword_label))

        if not clause_list:
            return []

        # Phase 2: batch classify only the clauses that need the model
        needs_model_idx = [i for i, (_, kl) in enumerate(clause_list) if kl is None]
        if needs_model_idx:
            needs_model_clauses = [clause_list[i][0] for i in needs_model_idx]
            raw = self.intent_classifier(needs_model_clauses, INTENT_LABELS)
            # pipeline returns a dict for a single string, list of dicts for a list
            if isinstance(raw, dict):
                raw = [raw]
            model_out = {idx: out for idx, out in zip(needs_model_idx, raw)}
        else:
            model_out = {}

        # Build results in original clause order
        results = []
        for i, (clause, keyword_label) in enumerate(clause_list):
            if keyword_label is not None:
                results.append({
                    "sentence": clause,
                    "label": keyword_label,
                    "score": 1.0,
                    "all_scores": {keyword_label: 1.0}
                })
            else:
                out = model_out[i]
                top_label = out["labels"][0]
                label = _keyword_override(clause, INTENT_DISPLAY[top_label])
                results.append({
                    "sentence": clause,
                    "label": label,
                    "score": round(out["scores"][0], 3),
                    "all_scores": {
                        INTENT_DISPLAY[l]: round(s, 3)
                        for l, s in zip(out["labels"], out["scores"])
                    }
                })
        return results

    # ------------------------------------------------------------------
    # Steps 4 & 5 — Named entity recognition + temporal expressions
    # spaCy extracts PERSON, DATE, TIME entities.
    # Informal references ("mom", "boss") are caught by the fallback list.
    # dateparser normalises raw date strings to ISO format.
    # ------------------------------------------------------------------
    def extract_entities(self, doc, text: str) -> dict:
        people, dates, times, locations = [], [], [], []

        for ent in doc.ents:
            if ent.label_ == "PERSON":
                people.append(ent.text)
            elif ent.label_ == "DATE":
                dates.append(ent.text)
            elif ent.label_ == "TIME":
                times.append(ent.text)
            elif ent.label_ in ("GPE", "LOC", "FAC"):
                locations.append(ent.text)

        lower = text.lower()
        for ref in INFORMAL_PEOPLE:
            if ref in lower and ref.capitalize() not in people:
                people.append(ref.capitalize())

        return {
            "people": _dedup(people),
            "dates": _dedup(dates),
            "times": _dedup(times),
            "locations": _dedup(locations)
        }

    def parse_temporal(self, date_strings: list) -> list:
        parsed = []
        for ds in date_strings:
            result = dateparser.parse(ds, settings={"PREFER_DATES_FROM": "future"})
            parsed.append({
                "original": ds,
                "parsed": result.isoformat() if result else None
            })
        return parsed

    # ------------------------------------------------------------------
    # Step 6 — Sentiment analysis
    # Single-label for short entries; detects "mixed" when sentence-level
    # sentiments disagree across a longer entry.
    # ------------------------------------------------------------------
    def analyze_sentiment(self, text: str) -> dict:
        result = self.sentiment_model(text)[0]
        return {
            "label": result["label"].lower(),
            "score": round(result["score"], 3)
        }

    def _sentence_sentiments(self, sentences: list) -> list:
        meaningful = [s for s in sentences if len(s.split()) >= 3]
        if not meaningful:
            return []
        results = self.sentiment_model(meaningful)
        return [r["label"].lower() for r in results]

    # ------------------------------------------------------------------
    # Step 7 — Emotion detection
    # Returns all emotion scores sorted by confidence.
    # ------------------------------------------------------------------
    def detect_emotions(self, text: str) -> list:
        raw = self.emotion_model(text)
        # transformers returns [[{...}]] or [{...}] depending on version
        scores = raw[0] if isinstance(raw[0], list) else raw
        return sorted(
            [{"label": r["label"], "score": round(r["score"], 3)} for r in scores],
            key=lambda x: x["score"],
            reverse=True
        )

    # ------------------------------------------------------------------
    # Step 8 — Structured extraction
    # Ties each action intent to its matched entities from the same sentence.
    # ------------------------------------------------------------------
    def build_structured_actions(self, intents: list, entities: dict) -> list:
        actions = []
        action_types = {"call", "appointment", "calendar", "reminder", "reflection"}

        for intent in intents:
            if intent["label"] not in action_types:
                continue
            lower = intent["sentence"].lower()
            actions.append({
                "intent": intent["label"],
                "sentence": intent["sentence"],
                "confidence": intent["score"],
                "people": [p for p in entities["people"] if p.lower() in lower],
                "dates": [d for d in entities["dates"] if d.lower() in lower],
                "times": [t for t in entities["times"] if t.lower() in lower]
            })
        return actions

    # ------------------------------------------------------------------
    # Main entry point — runs all 8 steps and returns combined output
    # ------------------------------------------------------------------
    def analyze(self, text: str) -> dict:
        doc = self.nlp(text)                    # parse once; reused by steps 1 and 4
        preprocessing = self.preprocess(doc)
        sentences = preprocessing["sentences"]

        intents = self.classify_intents(sentences)
        entities = self.extract_entities(doc, text)
        temporal = self.parse_temporal(entities["dates"] + entities["times"])
        sentiment = self.analyze_sentiment(text)
        emotions = self.detect_emotions(text)
        structured_actions = self.build_structured_actions(intents, entities)

        # Upgrade label to "mixed" when sentences disagree in polarity
        sentence_sentiments = self._sentence_sentiments(sentences)
        unique = set(sentence_sentiments)
        if "positive" in unique and "negative" in unique:
            sentiment["label"] = "mixed"

        # Also flag mixed when top emotions contain both positive and negative signals
        # (catches "overwhelmed but excited" that sentence-level sentiment misses)
        top_emotion_labels = {e["label"] for e in emotions[:3]}
        if top_emotion_labels & {"joy", "surprise"} and top_emotion_labels & {"anger", "disgust", "fear", "sadness"}:
            sentiment["label"] = "mixed"

        return {
            "preprocessing": preprocessing,
            "intents": intents,
            "entities": entities,
            "temporal": temporal,
            "sentiment": sentiment,
            "emotions": emotions,
            "structured_actions": structured_actions
        }


def _dedup(lst: list) -> list:
    return list(dict.fromkeys(lst))


def _keyword_override(clause: str, model_label: str) -> str:
    """Override model label when an unambiguous keyword pattern is present in the clause."""
    lower = clause.lower()
    tokens = set(lower.split())
    if _CALL_VERBS & tokens:
        return "call"
    if any(w in lower for w in _APPOINTMENT_WORDS):
        return "appointment"
    # "schedule/book/... a meeting" → appointment, not calendar
    if any(v in lower for v in _SCHEDULING_VERBS) and "meeting" in lower:
        return "appointment"
    # Calendar event noun stated without an action verb → calendar
    # (e.g. "Final exam is Dec 15th" but NOT "study for the exam")
    if (any(n in lower for n in _CALENDAR_NOUNS)
            and not any(v in lower for v in _CALENDAR_ACTION_GUARD)):
        return "calendar"
    return model_label


def _clean_parts(parts: list, min_words: int = 3) -> list:
    result = []
    for p in parts:
        p = re.sub(r'^(and|or|but|also)\s+', '', p.strip(), flags=re.IGNORECASE)
        if len(p.split()) >= min_words:
            result.append(p)
    return result


def _split_clauses(sentence: str) -> list:
    """
    Split a sentence into clauses for independent intent classification.

    Pass 1 — commas: "call mom, book dentist, submit report" → 3 clauses.
    Pass 2 — bare 'and': "call mom tomorrow and book dentist" → 2 clauses.
              Only fires when both sides have ≥4 words AND at least one side
              contains an action trigger word, so reflective coordinate phrases
              ("calm and grateful", "anxious and I cannot shake it") are left intact.
    """
    # Pass 1: comma split
    cleaned = _clean_parts(re.split(r',\s*', sentence))
    if len(cleaned) > 1:
        return cleaned

    # Pass 2: conjunction split with action-keyword guard
    and_parts = re.split(r'\s+and\s+', sentence, flags=re.IGNORECASE)
    if len(and_parts) > 1:
        cleaned = _clean_parts(and_parts, min_words=4)
        if len(cleaned) > 1:
            has_action = any(_AND_SPLIT_TRIGGERS & set(p.lower().split()) for p in cleaned)
            if has_action:
                return cleaned

    return [sentence]
