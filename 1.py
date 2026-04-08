from collections import Counter
import math
import random

import nltk
from nltk.corpus import brown


def ensure_brown_corpus():
    # Download the Brown corpus only if it is missing locally.
    try:
        nltk.data.find("corpora/brown")
    except LookupError:
        print("Brown corpus not found locally. Downloading it now...")
        nltk.download("brown", quiet=True)


class LanguageModel:
    def __init__(self, raw_sentences, min_freq=3):
        self.min_freq = min_freq
        self.vocabulary = set()
        self.unigram_counts = Counter()
        self.bigram_counts = Counter()
        self.trigram_counts = Counter()
        self.total_unigrams = 0

        self._build_vocab(raw_sentences)
        self._train(raw_sentences)

    def _build_vocab(self, sentences):
        # Build a fixed vocabulary from the training data and collapse rare words into <UNK>.
        word_freqs = Counter(word.lower() for sent in sentences for word in sent)
        self.vocabulary = {
            word for word, count in word_freqs.items() if count >= self.min_freq
        }
        self.vocabulary.update({"<UNK>", "<s>", "</s>"})
        self.vocab_size = len(self.vocabulary)

    def preprocess(self, sentence):
        # Add start/end markers and replace unseen words with <UNK>.
        processed = ["<s>", "<s>"]
        for word in sentence:
            word = word.lower()
            processed.append(word if word in self.vocabulary else "<UNK>")
        processed.append("</s>")
        return processed

    def _train(self, sentences):
        # Count unigrams, bigrams, and trigrams after preprocessing every sentence.
        for sent in sentences:
            proc_sent = self.preprocess(sent)
            for i, token in enumerate(proc_sent):
                self.unigram_counts[token] += 1
                if i >= 1:
                    self.bigram_counts[(proc_sent[i - 1], token)] += 1
                if i >= 2:
                    self.trigram_counts[(proc_sent[i - 2], proc_sent[i - 1], token)] += 1
        self.total_unigrams = sum(self.unigram_counts.values())

    def unigram_mle_log_prob(self, word):
        # MLE: P(word) = count(word) / total words.
        count = self.unigram_counts[word]
        if count == 0:
            return float("-inf")
        return math.log(count / self.total_unigrams)

    def bigram_mle_log_prob(self, w1, w2):
        # MLE: P(w2 | w1) = count(w1, w2) / count(w1).
        bigram_count = self.bigram_counts[(w1, w2)]
        unigram_count = self.unigram_counts[w1]
        if bigram_count == 0 or unigram_count == 0:
            return float("-inf")
        return math.log(bigram_count / unigram_count)

    def trigram_mle_log_prob(self, w1, w2, w3):
        # MLE: P(w3 | w1, w2) = count(w1, w2, w3) / count(w1, w2).
        trigram_count = self.trigram_counts[(w1, w2, w3)]
        bigram_count = self.bigram_counts[(w1, w2)]
        if trigram_count == 0 or bigram_count == 0:
            return float("-inf")
        return math.log(trigram_count / bigram_count)

    def laplace_bigram_log_prob(self, w1, w2, k=1.0):
        # Add-k smoothing prevents zero probabilities for unseen bigrams.
        bigram_count = self.bigram_counts[(w1, w2)]
        unigram_count = self.unigram_counts[w1]
        prob = (bigram_count + k) / (unigram_count + (k * self.vocab_size))
        return math.log(prob)

    def interpolated_trigram_log_prob(self, w1, w2, w3, lambdas=(0.6, 0.3, 0.1)):
        # Interpolation mixes trigram, bigram, and unigram probabilities.
        lambda_tri, lambda_bi, lambda_uni = lambdas

        trigram_den = self.bigram_counts[(w1, w2)]
        bigram_den = self.unigram_counts[w2]

        p_tri = self.trigram_counts[(w1, w2, w3)] / trigram_den if trigram_den else 0.0
        p_bi = self.bigram_counts[(w2, w3)] / bigram_den if bigram_den else 0.0
        p_uni = self.unigram_counts[w3] / self.total_unigrams if self.total_unigrams else 0.0

        prob = (lambda_tri * p_tri) + (lambda_bi * p_bi) + (lambda_uni * p_uni)
        if prob <= 0.0:
            return float("-inf")
        return math.log(prob)

    def calculate_perplexity(self, test_sentences, method="trigram_interp", **kwargs):
        # Perplexity measures how surprised the model is by unseen test text.
        log_prob_sum = 0.0
        token_count = 0

        for sent in test_sentences:
            proc_sent = self.preprocess(sent)
            for i in range(2, len(proc_sent)):
                w1, w2, w3 = proc_sent[i - 2], proc_sent[i - 1], proc_sent[i]

                if method == "unigram":
                    log_prob = self.unigram_mle_log_prob(w3)
                elif method == "bigram_mle":
                    log_prob = self.bigram_mle_log_prob(w2, w3)
                elif method == "trigram_mle":
                    log_prob = self.trigram_mle_log_prob(w1, w2, w3)
                elif method == "bigram_laplace":
                    log_prob = self.laplace_bigram_log_prob(w2, w3, kwargs.get("k", 1.0))
                elif method == "trigram_interp":
                    log_prob = self.interpolated_trigram_log_prob(
                        w1,
                        w2,
                        w3,
                        kwargs.get("lambdas", (0.6, 0.3, 0.1)),
                    )
                else:
                    raise ValueError(f"Unknown method: {method}")

                if math.isinf(log_prob) and log_prob < 0:
                    return float("inf")

                log_prob_sum += log_prob
                token_count += 1

        if token_count == 0:
            return float("inf")

        return math.exp(-log_prob_sum / token_count)

    def predict_next_words(self, w1, w2, top_n=5, lambdas=(0.6, 0.3, 0.1)):
        # Score every possible next word and return the most likely completions.
        w1 = w1.lower() if w1.lower() in self.vocabulary else "<UNK>"
        w2 = w2.lower() if w2.lower() in self.vocabulary else "<UNK>"

        candidates = []
        for candidate in self.vocabulary:
            if candidate in {"<s>", "</s>", "<UNK>"}:
                continue
            log_prob = self.interpolated_trigram_log_prob(w1, w2, candidate, lambdas)
            candidates.append((candidate, log_prob))

        candidates.sort(key=lambda item: item[1], reverse=True)
        return candidates[:top_n]


def split_data(sentences, train_ratio=0.8, seed=13):
    # Shuffle once with a fixed seed so the train/test split is reproducible.
    shuffled = list(sentences)
    random.Random(seed).shuffle(shuffled)
    split_index = int(len(shuffled) * train_ratio)
    return shuffled[:split_index], shuffled[split_index:]


if __name__ == "__main__":
    ensure_brown_corpus()

    print("\n=== N-Gram Language Model on Brown News/Reviews ===")
    # Use a subset of Brown for a manageable classroom demo.
    sentences = list(brown.sents(categories=["news", "reviews"]))[:5000]
    train_data, test_data = split_data(sentences, train_ratio=0.8, seed=13)

    model = LanguageModel(train_data, min_freq=3)

    print(f"Training sentences:   {len(train_data)}")
    print(f"Test sentences:       {len(test_data)}")
    print(f"Vocabulary size:      {model.vocab_size}")
    print("OOV handling token:   <UNK>")

    print("\n=== Intrinsic Evaluation: Test Perplexity ===")
    results = [
        ("Unigram MLE", model.calculate_perplexity(test_data, "unigram")),
        ("Bigram MLE", model.calculate_perplexity(test_data, "bigram_mle")),
        ("Trigram MLE", model.calculate_perplexity(test_data, "trigram_mle")),
        ("Bigram Laplace", model.calculate_perplexity(test_data, "bigram_laplace", k=1.0)),
        (
            "Trigram Interpolation",
            model.calculate_perplexity(test_data, "trigram_interp", lambdas=(0.6, 0.3, 0.1)),
        ),
    ]

    for label, score in results:
        rendered = "infinity" if math.isinf(score) else f"{score:.2f}"
        print(f"{label:<24}: {rendered}")

    print("\nConclusion:")
    print("- Raw bigram and trigram MLE can fail on unseen test sequences.")
    print("- Smoothed models assign non-zero probability to unseen events.")
    print("- The interpolated trigram model is the best candidate for autocomplete.")

    print("\n=== Interactive Autocomplete Demo ===")
    while True:
        user_input = input("Type exactly two words (or 'quit'): ").strip().split()
        if user_input and user_input[0].lower() == "quit":
            break
        if len(user_input) != 2:
            print("Please type exactly two words.")
            continue

        suggestions = model.predict_next_words(user_input[0], user_input[1], top_n=5)
        print(f"Top predictions after '{user_input[0]} {user_input[1]}':")
        for word, log_prob in suggestions:
            print(f"- {word} ({math.exp(log_prob):.4f})")
        print()
