# NLP Project: Open Exploration with N-Gram Language Models

This folder now contains a self-contained N-gram language modeling project that satisfies the assignment requirements without external dependencies like `nltk`.

## Files

- `ngram_project.py`: main implementation and demo
- `data/campus_announcements.txt`: custom one-sentence-per-line corpus
- `1.py`, `2.py`, `3.py`: earlier prototype scripts left in place

## Project idea

The final application is a **campus announcement language model**. It learns common academic announcement patterns and uses a trigram model to:

- predict likely next words for campus-style messages
- score the plausibility of new announcements
- compare raw MLE baselines against smoothed models using perplexity

## Assignment requirements covered

1. **N-gram modeling**  
   The script computes unigram, bigram, and trigram counts and MLE probabilities in log-space.

2. **Handling unknown words**  
   The model builds a fixed vocabulary from the training set and maps rare or unseen words to `<UNK>`.

3. **Smoothing / discounting**  
   The implementation includes:
   - Add-k smoothing for bigrams and trigrams
   - Linear interpolation for trigrams

4. **Intrinsic evaluation**  
   The script performs a deterministic train/dev/test split and reports held-out test perplexity.

## How to run

```bash
python ngram_project.py
```

## What the script prints

- corpus statistics
- best smoothing settings selected on the dev set
- test-set perplexity for:
  - unigram MLE
  - bigram MLE
  - trigram MLE
  - smoothed bigram/trigram models
- a short autocomplete and sentence-plausibility demo

## Suggested report summary

You can describe the project like this:

> I built a self-contained N-gram language model for campus announcements using a custom corpus. The system implements unigram, bigram, and trigram MLE models in log-space, handles OOV words using a fixed vocabulary and `<UNK>`, and applies Add-k smoothing plus linear interpolation to avoid zero probabilities. I used a train/dev/test split, tuned smoothing on the dev set, and evaluated final performance with perplexity on the held-out test set. The smoothed models achieved lower and finite perplexity compared with raw MLE baselines, showing that smoothing improves generalization on unseen text.
