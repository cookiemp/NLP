import math
import random
import re
from collections import Counter
from pathlib import Path


DATA_PATH = Path(__file__).parent / "data" / "campus_announcements.txt"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?|[.!?]")


def tokenize(text):
    return TOKEN_PATTERN.findall(text.lower())


def load_sentences(path):
    sentences = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        tokens = tokenize(line)
        if tokens:
            sentences.append(tokens)
    return sentences


def split_dataset(sentences, train_ratio=0.7, dev_ratio=0.15, seed=13):
    shuffled = list(sentences)
    random.Random(seed).shuffle(shuffled)
    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_dev = int(n_total * dev_ratio)
    train = shuffled[:n_train]
    dev = shuffled[n_train:n_train + n_dev]
    test = shuffled[n_train + n_dev:]
    return train, dev, test


class NGramLanguageModel:
    def __init__(self, train_sentences, min_freq=2):
        self.min_freq = min_freq
        self.vocabulary = set()
        self.unigram_counts = Counter()
        self.bigram_counts = Counter()
        self.trigram_counts = Counter()
        self.total_unigrams = 0
        self._build_vocabulary(train_sentences)
        self._train(train_sentences)

    def _build_vocabulary(self, sentences):
        counts = Counter(token for sent in sentences for token in sent)
        self.vocabulary = {token for token, freq in counts.items() if freq >= self.min_freq}
        self.vocabulary.update({"<UNK>", "<s>", "</s>"})
        self.vocab_size = len(self.vocabulary)

    def preprocess(self, sentence):
        normalized = ["<s>", "<s>"]
        for token in sentence:
            normalized.append(token if token in self.vocabulary else "<UNK>")
        normalized.append("</s>")
        return normalized

    def _train(self, sentences):
        for sentence in sentences:
            tokens = self.preprocess(sentence)
            for i, token in enumerate(tokens):
                self.unigram_counts[token] += 1
                if i >= 1:
                    self.bigram_counts[(tokens[i - 1], token)] += 1
                if i >= 2:
                    self.trigram_counts[(tokens[i - 2], tokens[i - 1], token)] += 1
        self.total_unigrams = sum(self.unigram_counts.values())

    def unigram_mle_log_prob(self, token):
        count = self.unigram_counts[token]
        if count == 0:
            return float("-inf")
        return math.log(count / self.total_unigrams)

    def bigram_mle_log_prob(self, prev_token, token):
        numerator = self.bigram_counts[(prev_token, token)]
        denominator = self.unigram_counts[prev_token]
        if numerator == 0 or denominator == 0:
            return float("-inf")
        return math.log(numerator / denominator)

    def trigram_mle_log_prob(self, prev_prev_token, prev_token, token):
        numerator = self.trigram_counts[(prev_prev_token, prev_token, token)]
        denominator = self.bigram_counts[(prev_prev_token, prev_token)]
        if numerator == 0 or denominator == 0:
            return float("-inf")
        return math.log(numerator / denominator)

    def bigram_add_k_log_prob(self, prev_token, token, k=1.0):
        numerator = self.bigram_counts[(prev_token, token)] + k
        denominator = self.unigram_counts[prev_token] + (k * self.vocab_size)
        return math.log(numerator / denominator)

    def trigram_add_k_log_prob(self, prev_prev_token, prev_token, token, k=1.0):
        numerator = self.trigram_counts[(prev_prev_token, prev_token, token)] + k
        denominator = self.bigram_counts[(prev_prev_token, prev_token)] + (k * self.vocab_size)
        return math.log(numerator / denominator)

    def interpolated_trigram_log_prob(self, prev_prev_token, prev_token, token, lambdas):
        lambda_tri, lambda_bi, lambda_uni = lambdas

        tri_den = self.bigram_counts[(prev_prev_token, prev_token)]
        bi_den = self.unigram_counts[prev_token]

        p_tri = self.trigram_counts[(prev_prev_token, prev_token, token)] / tri_den if tri_den else 0.0
        p_bi = self.bigram_counts[(prev_token, token)] / bi_den if bi_den else 0.0
        p_uni = self.unigram_counts[token] / self.total_unigrams if self.total_unigrams else 0.0

        probability = (lambda_tri * p_tri) + (lambda_bi * p_bi) + (lambda_uni * p_uni)
        if probability <= 0.0:
            return float("-inf")
        return math.log(probability)

    def sentence_log_probability(self, sentence, method, **kwargs):
        tokens = self.preprocess(sentence)
        log_prob_sum = 0.0
        predicted_tokens = 0

        for i in range(2, len(tokens)):
            prev_prev_token, prev_token, token = tokens[i - 2], tokens[i - 1], tokens[i]
            if method == "unigram_mle":
                log_prob = self.unigram_mle_log_prob(token)
            elif method == "bigram_mle":
                log_prob = self.bigram_mle_log_prob(prev_token, token)
            elif method == "trigram_mle":
                log_prob = self.trigram_mle_log_prob(prev_prev_token, prev_token, token)
            elif method == "bigram_add_k":
                log_prob = self.bigram_add_k_log_prob(prev_token, token, kwargs.get("k", 1.0))
            elif method == "trigram_add_k":
                log_prob = self.trigram_add_k_log_prob(prev_prev_token, prev_token, token, kwargs.get("k", 1.0))
            elif method == "trigram_interpolation":
                log_prob = self.interpolated_trigram_log_prob(
                    prev_prev_token,
                    prev_token,
                    token,
                    kwargs.get("lambdas", (0.6, 0.3, 0.1)),
                )
            else:
                raise ValueError(f"Unknown method: {method}")

            if math.isinf(log_prob) and log_prob < 0:
                return float("-inf"), predicted_tokens + 1

            log_prob_sum += log_prob
            predicted_tokens += 1

        return log_prob_sum, predicted_tokens

    def perplexity(self, sentences, method, **kwargs):
        total_log_prob = 0.0
        total_predictions = 0

        for sentence in sentences:
            sent_log_prob, sent_predictions = self.sentence_log_probability(sentence, method, **kwargs)
            if math.isinf(sent_log_prob) and sent_log_prob < 0:
                return float("inf")
            total_log_prob += sent_log_prob
            total_predictions += sent_predictions

        if total_predictions == 0:
            return float("inf")

        average_negative_log_prob = -total_log_prob / total_predictions
        return math.exp(average_negative_log_prob)

    def top_next_words(self, context, method="trigram_interpolation", top_n=5, **kwargs):
        context_tokens = [token if token in self.vocabulary else "<UNK>" for token in tokenize(context)]
        padded = ["<s>", "<s>"] + context_tokens
        prev_prev_token, prev_token = padded[-2], padded[-1]

        scored = []
        for candidate in sorted(self.vocabulary):
            if candidate in {"<s>", "</s>", "<UNK>"}:
                continue
            if method == "trigram_interpolation":
                log_prob = self.interpolated_trigram_log_prob(
                    prev_prev_token,
                    prev_token,
                    candidate,
                    kwargs.get("lambdas", (0.6, 0.3, 0.1)),
                )
            elif method == "trigram_add_k":
                log_prob = self.trigram_add_k_log_prob(
                    prev_prev_token,
                    prev_token,
                    candidate,
                    kwargs.get("k", 1.0),
                )
            else:
                raise ValueError("Next-word suggestions are implemented for smoothed trigram models only.")
            scored.append((candidate, log_prob))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_n]


def tune_add_k(model, dev_sentences):
    candidate_ks = [0.1, 0.25, 0.5, 0.75, 1.0]
    best_k = None
    best_perplexity = float("inf")

    for k in candidate_ks:
        perplexity = model.perplexity(dev_sentences, "trigram_add_k", k=k)
        if perplexity < best_perplexity:
            best_perplexity = perplexity
            best_k = k

    return best_k, best_perplexity


def tune_interpolation(model, dev_sentences):
    candidate_lambdas = [
        (0.7, 0.2, 0.1),
        (0.6, 0.3, 0.1),
        (0.5, 0.3, 0.2),
        (0.5, 0.25, 0.25),
        (0.4, 0.4, 0.2),
        (0.34, 0.33, 0.33),
    ]
    best_lambdas = None
    best_perplexity = float("inf")

    for lambdas in candidate_lambdas:
        perplexity = model.perplexity(dev_sentences, "trigram_interpolation", lambdas=lambdas)
        if perplexity < best_perplexity:
            best_perplexity = perplexity
            best_lambdas = lambdas

    return best_lambdas, best_perplexity


def print_table(rows):
    width_left = max(len(label) for label, _ in rows)
    for label, value in rows:
        print(f"{label:<{width_left}} : {value}")


def run_demo(model, interpolation_lambdas):
    contexts = [
        "the library",
        "the department will",
        "students should",
        "please collect",
    ]

    print("\nAPPLICATION DEMO: CAMPUS ANNOUNCEMENT AUTOCOMPLETE")
    for context in contexts:
        suggestions = model.top_next_words(
            context,
            method="trigram_interpolation",
            lambdas=interpolation_lambdas,
            top_n=5,
        )
        formatted = ", ".join(f"{word} ({math.exp(log_prob):.4f})" for word, log_prob in suggestions)
        print(f"- Context '{context}' -> {formatted}")

    plausible = tokenize("the library opens early during exam week")
    odd = tokenize("the cafeteria begins training at seven tomorrow")

    plausible_ppl = model.perplexity([plausible], "trigram_interpolation", lambdas=interpolation_lambdas)
    odd_ppl = model.perplexity([odd], "trigram_interpolation", lambdas=interpolation_lambdas)

    print("\nAPPLICATION DEMO: SENTENCE PLAUSIBILITY")
    print(f"- Plausible sentence perplexity : {plausible_ppl:.2f}")
    print(f"- Odd sentence perplexity       : {odd_ppl:.2f}")


def main():
    sentences = load_sentences(DATA_PATH)
    train_sentences, dev_sentences, test_sentences = split_dataset(sentences)
    model = NGramLanguageModel(train_sentences, min_freq=2)

    best_k, best_dev_add_k = tune_add_k(model, dev_sentences)
    best_lambdas, best_dev_interp = tune_interpolation(model, dev_sentences)

    test_results = [
        ("Unigram MLE", model.perplexity(test_sentences, "unigram_mle")),
        ("Bigram MLE", model.perplexity(test_sentences, "bigram_mle")),
        ("Trigram MLE", model.perplexity(test_sentences, "trigram_mle")),
        (f"Bigram Add-k (k={best_k})", model.perplexity(test_sentences, "bigram_add_k", k=best_k)),
        (f"Trigram Add-k (k={best_k})", model.perplexity(test_sentences, "trigram_add_k", k=best_k)),
        (
            f"Trigram Interpolation {best_lambdas}",
            model.perplexity(test_sentences, "trigram_interpolation", lambdas=best_lambdas),
        ),
    ]

    print("N-GRAM LANGUAGE MODEL PROJECT")
    print("=============================")
    print_table(
        [
            ("Dataset path", str(DATA_PATH)),
            ("Total sentences", str(len(sentences))),
            ("Train / Dev / Test", f"{len(train_sentences)} / {len(dev_sentences)} / {len(test_sentences)}"),
            ("Vocabulary size", str(model.vocab_size)),
            ("OOV token", "<UNK>"),
        ]
    )

    print("\nDEV SET TUNING")
    print_table(
        [
            ("Best trigram add-k", f"k={best_k} with perplexity {best_dev_add_k:.2f}"),
            ("Best interpolation", f"{best_lambdas} with perplexity {best_dev_interp:.2f}"),
        ]
    )

    print("\nTEST SET PERPLEXITY")
    for label, score in test_results:
        rendered = "infinity" if math.isinf(score) else f"{score:.2f}"
        print(f"- {label}: {rendered}")

    smoothed_scores = [score for _, score in test_results if not math.isinf(score)]
    best_smoothed = min(smoothed_scores) if smoothed_scores else float("inf")
    raw_trigram = dict(test_results)["Trigram MLE"]

    print("\nCONCLUSION")
    if math.isinf(raw_trigram):
        print("- Raw trigram MLE assigns zero probability to unseen test trigrams, so its perplexity is infinite.")
    print(f"- The best smoothed model achieves finite lower perplexity on the held-out test set: {best_smoothed:.2f}.")
    print("- This demonstrates why smoothing is necessary for realistic language modeling.")

    run_demo(model, best_lambdas)


if __name__ == "__main__":
    main()
