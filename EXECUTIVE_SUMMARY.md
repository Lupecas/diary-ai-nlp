# Executive Summary — Diary AI

## What we built

Diary AI is a web application that reads a free-text diary entry and automatically extracts what you need to do, when, with whom, and how you feel — turning a personal journal into a personal action plan.

## The problem

Busy people write diary entries that contain hidden tasks: a call to make, an appointment to book, a deadline to remember. Most journaling apps store text but don't act on it. Finding and organising these items manually takes time and mental effort.

## Our solution

A user types (or speaks) a diary entry in a clean web interface and clicks "Analyze". Within seconds, the app returns:

- **Action cards** — each call, appointment, calendar event, and reminder, with the relevant person and date pre-filled
- **Sentiment and emotion** — whether the entry feels positive, negative, or mixed, and the dominant emotion (joy, anxiety, sadness, etc.)
- **Mood trend** — a chart showing emotional state across entries over time
- **Export** — all extracted data as a downloadable JSON file

## How it works

The entry is sent to a Python backend that runs it through eight NLP steps using industry-standard open-source models: spaCy for text parsing and entity recognition, and three HuggingFace Transformer models for intent classification, sentiment analysis, and emotion detection. No data is sent to external services.

## What we measured

We tested the system against 51 labelled diary entries covering calls, appointments, reminders, calendar events, multi-intent entries, and edge cases.

| What we measured | Score |
|-----------------|-------|
| Correct intent detection (single-intent entries) | 75% |
| Sentiment accuracy | 92% |
| Sentiment F1 score | 0.92 |

We also documented six failure modes — cases where the system makes predictable errors — and applied one fix during the project that raised sentiment accuracy from 64% to 92%.

## Who this is for

Anyone who journals regularly and wants a smarter way to capture action items and track emotional patterns — students, professionals, or anyone managing a busy schedule through writing.

## What's next

The core system works end to end. Future versions could add Google Calendar integration, multi-language support, and a fine-tuned intent classifier trained on real diary data to close the remaining accuracy gaps.
