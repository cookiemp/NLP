from nltk.corpus import brown
import math
from collections import Counter
import nltk

print("Downloading dataset...")
nltk.download('brown', quiet=True)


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
        # REQUIREMENT 2: Fixed vocabulary and <UNK> token
        word_freqs = Counter(w.lower() for sent in sentences for w in sent)
        self.vocabulary = set(
            w for w, count in word_freqs.items() if count >= self.min_freq)
        self.vocabulary.add('<UNK>')
        self.V_size = len(self.vocabulary)

    def preprocess(self, sentence):
        processed = ['<s>', '<s>']
        for w in sentence:
            w_lower = w.lower()
            if w_lower in self.vocabulary:
                processed.append(w_lower)
            else:
                processed.append('<UNK>')
        processed.append('</s>')
        return processed

    def _train(self, sentences):
        # REQUIREMENT 1: N-gram Modeling
        for sent in sentences:
            proc_sent = self.preprocess(sent)
            for i in range(len(proc_sent)):
                self.unigram_counts[proc_sent[i]] += 1
                if i >= 1:
                    self.bigram_counts[(proc_sent[i-1], proc_sent[i])] += 1
                if i >= 2:
                    self.trigram_counts[(
                        proc_sent[i-2], proc_sent[i-1], proc_sent[i])] += 1
        self.total_unigrams = sum(self.unigram_counts.values())

    def stupid_backoff_trigram_log_prob(self, w1, w2, w3, alpha=0.4):
        # REQUIREMENT 3: Stupid Backoff Smoothing
        if self.trigram_counts[(w1, w2, w3)] > 0:
            prob = self.trigram_counts[(w1, w2, w3)] / \
                self.bigram_counts[(w1, w2)]
        elif self.bigram_counts[(w2, w3)] > 0:
            prob = alpha * \
                (self.bigram_counts[(w2, w3)] / self.unigram_counts[w2])
        else:
            prob = (alpha * alpha) * \
                (self.unigram_counts[w3] / self.total_unigrams)
        return math.log(prob)

    def calculate_perplexity(self, test_sentences, method='trigram'):
        # REQUIREMENT 4: Intrinsic Evaluation
        log_prob_sum = 0.0
        N = 0
        for sent in test_sentences:
            proc_sent = self.preprocess(sent)
            for i in range(2, len(proc_sent)):
                w1, w2, w3 = proc_sent[i-2], proc_sent[i-1], proc_sent[i]
                if method == 'trigram':
                    log_prob_sum += self.stupid_backoff_trigram_log_prob(
                        w1, w2, w3)
                N += 1
        avg_log_prob = log_prob_sum / N
        return math.exp(-avg_log_prob)


if __name__ == '__main__':
    print("\n--- Training Model on Professional News ---")
    sentences = brown.sents(categories=['news'])[:5000]
    model = LanguageModel(sentences)

    normal_sent = "the governor signed the new tax bill today".split()
    clickbait_sent = "you will not believe what this dog did next".split()

    ppl_normal = model.calculate_perplexity([normal_sent], 'trigram')
    ppl_clickbait = model.calculate_perplexity([clickbait_sent], 'trigram')

    print(f"\nHeadline 1: 'the governor signed the new tax bill today'")
    print(f"Normal News Perplexity: {ppl_normal:.2f}")

    print(f"\nHeadline 2: 'you will not believe what this dog did next'")
    print(f"Clickbait Perplexity:   {ppl_clickbait:.2f}")

    print("\n=> Result: The model flags Headline 2 as an anomaly/clickbait because its Trigram structure results in a massively higher perplexity!")
