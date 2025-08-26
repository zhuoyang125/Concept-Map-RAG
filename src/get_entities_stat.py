import spacy
from spacy.matcher import Matcher
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from collections import Counter, defaultdict
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold
import numpy as np
import math

def extract_justeson_katz_concepts(text, nlp):
    doc = nlp(text)
    matcher = Matcher(nlp.vocab)
    patterns = [
        [{"POS": {"IN": ["ADJ", "NOUN"]}, "OP": "+"}],
        [
            {"POS": {"IN": ["ADJ", "NOUN"]}, "OP": "*"},
            {"POS": "ADP"},
            {"POS": {"IN": ["ADJ", "NOUN", "DET"]}, "OP": "*"},
            {"POS": "NOUN"}
        ],
        [{"TEXT": {"REGEX": r"^[a-zA-Z]+-[a-zA-Z]+"}}, {"POS": "NOUN", "OP": "*"}],
        [{"TAG": "VBG"}, {"POS": {"IN": ["ADJ", "NOUN"]}, "OP": "*"}, {"POS": "NOUN"}]
    ]
    for i, pattern in enumerate(patterns):
        matcher.add(f"JK_PATTERN_{i}", [pattern])
    matches = matcher(doc)
    concepts = []
    for match_id, start, end in matches:
        span = doc[start:end]
        concept = span.text.strip()
        if (len(concept.split()) >= 1 and
            span[-1].pos_ == "NOUN" and
            not all(token.is_stop for token in span) and
            len(concept) > 2):
            concepts.append(concept)
    # Remove duplicates while preserving order
    seen = set()
    filtered_concepts = []
    for concept in concepts:
        if concept.lower() not in seen:
            seen.add(concept.lower())
            filtered_concepts.append(concept)
    return filtered_concepts

def filter_concepts(concepts, nlp):
    filtered_concepts = []
    for concept in concepts:
        tokens = concept.split()
        if tokens[0].lower() in nlp.Defaults.stop_words or tokens[-1].lower() in nlp.Defaults.stop_words:
            continue
        filtered_concepts.append(concept)
    return filtered_concepts

def get_all_ngram_counts(tokens, max_n):
    ngram_freqs = defaultdict(Counter)
    for n in range(1, max_n+1):
        ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
        ngram_freqs[n].update(ngrams)
    return ngram_freqs

def log_likelihood_ngram_general(ngram, ngram_freqs, epsilon=1e-10):
    k = len(ngram)
    if k < 2:
        return 0.0
    ngram_counts = ngram_freqs[k]
    prefix_counts = ngram_freqs[k-1]
    suffix_counts = ngram_freqs[k-1]
    N = sum(ngram_counts.values())
    f_c = ngram_counts[ngram]
    prefix = ngram[:-1]
    suffix = ngram[1:]
    f_prefix = prefix_counts[prefix]
    f_suffix = suffix_counts[suffix]
    E_c = (f_prefix * f_suffix) / N if N > 0 else 0
    if f_c == 0 or E_c == 0 or N - f_c == 0 or N - E_c == 0:
        return 0.0
    llr = 2 * (
        f_c * math.log((f_c + epsilon) / (E_c + epsilon)) +
        (N - f_c) * math.log((N - f_c + epsilon) / (N - E_c + epsilon))
    )
    return llr

def compute_phraseness_scores(candidates, tokens):
    max_len = max(len(c.split()) for c in candidates)
    ngram_freqs = get_all_ngram_counts(tokens, max_len)
    phraseness_scores = []
    for cand in candidates:
        ngram = tuple(cand.split())
        score = log_likelihood_ngram_general(ngram, ngram_freqs)
        phraseness_scores.append(score)
    phraseness_scores = np.array(phraseness_scores)
    phrase_z = (phraseness_scores - np.mean(phraseness_scores)) / (np.std(phraseness_scores) + 1e-10)
    return phrase_z

def compute_informativeness_scores(candidates, model, wiki_centroid):
    candidate_vecs = model.encode(candidates, normalize_embeddings=True)
    def informativeness(candidate_vec):
        sim = cosine_similarity(candidate_vec.reshape(1,-1), wiki_centroid.reshape(1,-1))[0][0]
        return 1 - sim
    candidate_informativeness = np.array([informativeness(vec) for vec in candidate_vecs])
    info_z = (candidate_informativeness - np.mean(candidate_informativeness)) / (np.std(candidate_informativeness) + 1e-10)
    return info_z

def remove_redundant_phrases(phrases_scores):
    phrases_scores = sorted(phrases_scores, key=lambda x: -x[1])
    selected = []
    for phrase, score in phrases_scores:
        if not any(phrase in sel for sel, _ in selected):
            selected.append((phrase, score))
    return selected

def extract_justeson_katz_concepts(text, nlp):
    doc = nlp(text)
    matcher = Matcher(nlp.vocab)
    patterns = [
        [{"POS": {"IN": ["ADJ", "NOUN"]}, "OP": "+"}],
        [
            {"POS": {"IN": ["ADJ", "NOUN"]}, "OP": "*"},
            {"POS": "ADP"},
            {"POS": {"IN": ["ADJ", "NOUN", "DET"]}, "OP": "*"},
            {"POS": "NOUN"}
        ],
        [{"TEXT": {"REGEX": r"^[a-zA-Z]+-[a-zA-Z]+"}}, {"POS": "NOUN", "OP": "*"}],
        [{"TAG": "VBG"}, {"POS": {"IN": ["ADJ", "NOUN"]}, "OP": "*"}, {"POS": "NOUN"}]
    ]
    for i, pattern in enumerate(patterns):
        matcher.add(f"JK_PATTERN_{i}", [pattern])
    matches = matcher(doc)
    concepts = []
    for match_id, start, end in matches:
        span = doc[start:end]
        concept = span.text.strip()
        if (len(concept.split()) >= 1 and
            span[-1].pos_ == "NOUN" and
            not all(token.is_stop for token in span) and
            len(concept) > 2):
            concepts.append(concept)
    # Remove duplicates while preserving order
    seen = set()
    filtered_concepts = []
    for concept in concepts:
        if concept.lower() not in seen:
            seen.add(concept.lower())
            filtered_concepts.append(concept)
    return filtered_concepts

def filter_concepts(concepts, nlp):
    filtered_concepts = []
    for concept in concepts:
        tokens = concept.split()
        if tokens[0].lower() in nlp.Defaults.stop_words or tokens[-1].lower() in nlp.Defaults.stop_words:
            continue
        filtered_concepts.append(concept)
    return filtered_concepts

def get_all_ngram_counts(tokens, max_n):
    ngram_freqs = defaultdict(Counter)
    for n in range(1, max_n+1):
        ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
        ngram_freqs[n].update(ngrams)
    return ngram_freqs

def log_likelihood_ngram_general(ngram, ngram_freqs, epsilon=1e-10):
    k = len(ngram)
    if k < 2:
        return 0.0
    ngram_counts = ngram_freqs[k]
    prefix_counts = ngram_freqs[k-1]
    suffix_counts = ngram_freqs[k-1]
    N = sum(ngram_counts.values())
    f_c = ngram_counts[ngram]
    prefix = ngram[:-1]
    suffix = ngram[1:]
    f_prefix = prefix_counts[prefix]
    f_suffix = suffix_counts[suffix]
    E_c = (f_prefix * f_suffix) / N if N > 0 else 0
    if f_c == 0 or E_c == 0 or N - f_c == 0 or N - E_c == 0:
        return 0.0
    llr = 2 * (
        f_c * math.log((f_c + epsilon) / (E_c + epsilon)) +
        (N - f_c) * math.log((N - f_c + epsilon) / (N - E_c + epsilon))
    )
    return llr

def compute_phraseness_scores(candidates, tokens):
    max_len = max(len(c.split()) for c in candidates)
    ngram_freqs = get_all_ngram_counts(tokens, max_len)
    phraseness_scores = []
    for cand in candidates:
        ngram = tuple(cand.split())
        score = log_likelihood_ngram_general(ngram, ngram_freqs)
        phraseness_scores.append(score)
    phraseness_scores = np.array(phraseness_scores)
    phrase_z = (phraseness_scores - np.mean(phraseness_scores)) / (np.std(phraseness_scores) + 1e-10)
    return phrase_z

def compute_informativeness_scores(candidates, model, wiki_centroid):
    candidate_vecs = model.encode(candidates, normalize_embeddings=True)
    def informativeness(candidate_vec):
        sim = cosine_similarity(candidate_vec.reshape(1,-1), wiki_centroid.reshape(1,-1))[0][0]
        return 1 - sim
    candidate_informativeness = np.array([informativeness(vec) for vec in candidate_vecs])
    info_z = (candidate_informativeness - np.mean(candidate_informativeness)) / (np.std(candidate_informativeness) + 1e-10)
    return info_z

def remove_redundant_phrases(phrases_scores):
    phrases_scores = sorted(phrases_scores, key=lambda x: -x[1])
    selected = []
    for phrase, score in phrases_scores:
        if not any(phrase in sel for sel, _ in selected):
            selected.append((phrase, score))
    return selected

def stability_threshold(scores,
                        candidate_thresholds=None,
                        n_splits=10,
                        stability_metric='std',
                        random_state=0):
    """
    Evaluate stability of acceptance rates across folds for many thresholds.
    """
    scores = np.asarray(scores).flatten()  # Ensure 1D numpy array
    
    candidate_thresholds = np.asarray(candidate_thresholds)
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    stability_scores = []
    acceptance_rates = np.zeros((len(candidate_thresholds), n_splits))
    
    for ti, t in enumerate(candidate_thresholds):
        rates = []
        for fi, (train_idx, test_idx) in enumerate(kf.split(scores)):
            # Convert to numpy array and ensure proper indexing
            test_idx = np.asarray(test_idx)
            test_scores = scores[test_idx]
            acceptance_rate = np.mean(test_scores >= t)
            rates.append(acceptance_rate)
            acceptance_rates[ti, fi] = acceptance_rate
        
        rates = np.array(rates)
        if stability_metric == 'std':
            stability = 1.0 / (1.0 + np.std(rates))
        elif stability_metric == 'range':
            stability = 1.0 / (1.0 + (np.max(rates) - np.min(rates)))
        else:
            raise ValueError("stability_metric must be 'std' or 'range'")
        
        stability_scores.append(stability)
    
    stability_scores = np.array(stability_scores)
    best_idx = np.argmax(stability_scores)
    best_threshold = candidate_thresholds[best_idx]
    
    return best_threshold

def extract_concepts_stat(text, model_name='all-mpnet-base-v2', alpha=0.6, ratio_to_filter=0.5):
    # initialisation
    model = SentenceTransformer(model_name)
    nlp = spacy.load("en_core_web_sm")
    wiki_centroid = load_or_compute_wiki_centroid(model)

    # Extract candidate concepts
    candidate_concepts = extract_justeson_katz_concepts(text, nlp)
    filtered_concepts = filter_concepts(candidate_concepts, nlp)

    # Phraseness scoring
    tokens = [tok for tok in text.split()]
    phrase_z = compute_phraseness_scores(filtered_concepts, tokens)

    # Informativeness scoring
    info_z = compute_informativeness_scores(filtered_concepts, model, wiki_centroid)

    # Combine scores
    beta = 1 - alpha
    seed_rank = alpha * phrase_z + beta * info_z
    overall_scores = {candidate: seed for seed, candidate in zip(seed_rank, filtered_concepts)}
    sorted_candidates = sorted(overall_scores.items(), key=lambda x: x[1], reverse=True)

    # Remove redundant phrases
    filtered_sorted_candidates = remove_redundant_phrases(sorted_candidates)
    num_to_keep = int(ratio_to_filter * len(filtered_sorted_candidates))
    return [candidate for candidate, score in filtered_sorted_candidates[:num_to_keep]]


def load_or_compute_wiki_centroid(model, cache_path='wiki_centroid.npy', n_articles=5000):
    try:
        wiki_centroid = np.load(cache_path)
    except FileNotFoundError:
        wiki = load_dataset("wikipedia", "20220301.en", split="train", streaming=True)
        wiki_subset = list(wiki.take(n_articles))
        wiki_sentences = []
        for article in wiki_subset:
            wiki_sentences.extend(article['text'].split('. '))
        wiki_sentences = [s.strip() for s in wiki_sentences if len(s.strip()) > 10]
        sampled_wiki = wiki_sentences[:n_articles]
        wiki_vecs = model.encode(sampled_wiki, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
        wiki_centroid = np.mean(wiki_vecs, axis=0)
        np.save(cache_path, wiki_centroid)
    return wiki_centroid
