from nltk.corpus import gutenberg
import math
from collections import Counter
import nltk

print("Loading datasets and tokenizers...")
nltk.download('gutenberg', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)


class LanguageModel:
    def __init__(self, raw_sentences, shared_vocab):
        self.vocabulary = shared_vocab
        self.V_size = len(self.vocabulary)
        self.unigram_counts = Counter()
        self.bigram_counts = Counter()
        self.trigram_counts = Counter()
        self.total_unigrams = 0

        self._train(raw_sentences)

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
        # REQUIREMENT 1: Extract N-Grams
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

    def interpolated_log_prob(self, w1, w2, w3, l1=0.6, l2=0.3, l3=0.1):
        # REQUIREMENT 3: Linear Interpolation Smoothing (Slide 60)
        # We blend Trigram (60%), Bigram (30%), and Unigram (10%)

        p_tri = self.trigram_counts[(
            w1, w2, w3)] / self.bigram_counts[(w1, w2)] if self.bigram_counts[(w1, w2)] > 0 else 0
        p_bi = self.bigram_counts[(
            w2, w3)] / self.unigram_counts[w2] if self.unigram_counts[w2] > 0 else 0
        p_uni = self.unigram_counts[w3] / \
            self.total_unigrams if self.total_unigrams > 0 else 0

        prob = (l1 * p_tri) + (l2 * p_bi) + (l3 * p_uni)

        # Absolute fallback to avoid math domain error (log of 0)
        if prob == 0:
            prob = 1e-10

        return math.log(prob)

    def calculate_perplexity(self, test_sentences):
        # REQUIREMENT 4: Perplexity Evaluation
        log_prob_sum = 0.0
        N = 0
        for sent in test_sentences:
            proc_sent = self.preprocess(sent)
            for i in range(2, len(proc_sent)):
                w1, w2, w3 = proc_sent[i-2], proc_sent[i-1], proc_sent[i]
                log_prob_sum += self.interpolated_log_prob(w1, w2, w3)
                N += 1
        avg_log_prob = log_prob_sum / N
        return math.exp(-avg_log_prob)


if __name__ == '__main__':
    # Grab 4000 sentences from each to train
    austen_sents = gutenberg.sents('austen-emma.txt')[:4000]
    shakes_sents = gutenberg.sents(
        'shakespeare-hamlet.txt')[:4000]  # Switched to Hamlet!

    print("Building a SHARED vocabulary to make the comparison fair...")
    all_sents = austen_sents + shakes_sents
    word_freqs = Counter(w.lower() for sent in all_sents for w in sent)
    shared_vocab = set(w for w, count in word_freqs.items() if count >= 3)
    shared_vocab.add('<UNK>')

    print("Training Model A: Jane Austen (Emma)...")
    model_austen = LanguageModel(austen_sents, shared_vocab)

    print("Training Model B: Shakespeare (Hamlet)...")
    model_shakes = LanguageModel(shakes_sents, shared_vocab)

    print("\n--- Interactive Author Classifier ---")
    print("Models use Linear Interpolation Smoothing (60% Tri, 30% Bi, 10% Uni).")
    print("Lower perplexity = Model thinks it matches the author's style.")

    while True:
        txt = input("\nType a sentence (or 'quit'): ").strip()
        if txt.lower() == 'quit':
            break
        if not txt:
            continue

        test_sent = nltk.word_tokenize(txt)

        ppl_austen = model_austen.calculate_perplexity([test_sent])
        ppl_shakes = model_shakes.calculate_perplexity([test_sent])

        print(f"Jane Austen Perplexity: {ppl_austen:.2f}")
        print(f"Shakespeare Perplexity: {ppl_shakes:.2f}")

        if ppl_austen < ppl_shakes:
            print("=> Prediction: JANE AUSTEN wrote this!")
        else:
            print("=> Prediction: SHAKESPEARE wrote this!")
