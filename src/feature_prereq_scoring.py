import json, sys, os, re, math, itertools, random
from typing import List, Dict, Tuple, Iterable
import numpy as np
import diskcache
from functools import lru_cache
from sentence_transformers import SentenceTransformer
import pywikibot
from pywikibot import textlib

SITE = pywikibot.Site("en", "wikipedia")
cache = diskcache.Cache('wiki_links_cache')

# Utilities
def zscore(arr: np.ndarray) -> np.ndarray:
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd == 0.0:
        return np.zeros_like(arr)
    return (arr - mu) / sd

# Wikipedia Features 
def _canon_page(title):
    if not title or not isinstance(title, str)  :
        return None
    p = pywikibot.Page(SITE, title)
    if p.isRedirectPage(): p = p.getRedirectTarget()
    return p if p.exists() and p.namespace()==0 else None

# @lru_cache(maxsize=200_000)
@cache.memoize()
def _outlinks_all(title):  # ALL links in the article (not just lead)
    print(f'Getting links for {title}...')
    p = _canon_page(title)
    if not p: return set()
    txt = p.text
    out = set()
    for m in pywikibot.link_regex.finditer(txt):
        raw = m['title'].split('#',1)[0]
        if ':' in raw and raw.split(':',1)[0].lower() not in {'','0'}:
            # skip non-article namespaces quickly
            ns = raw.split(':',1)[0].lower()
            if ns in {'file','image','category','cat','media','wikipedia','wikt','wiktionary','commons',
                      'help','template','portal','draft','module','special','book','timedtext'}:
                continue
        q = _canon_page(raw)
        if q: out.add(q.title(with_ns=False))
    return out

# @lru_cache(maxsize=50_000)
@cache.memoize()
def get_titles(concept: str) -> List[str]:
    page = pywikibot.Page(SITE, concept)
    titles = {page.title(with_ns=False).lower()}
    for redir in page.backlinks(filter_redirects=True):
        titles.add(redir.title(with_ns=False).lower())
    return sorted(titles)
    
_token_re = re.compile(r"[A-Za-z0-9']+(?:-[A-Za-z0-9']+)*")

def tokenize(text: str) -> List[str]:
    return _token_re.findall(text.lower())

def lead_contains(p: pywikibot.Page, y_titles: List[str]) -> bool:
    """True iff any phrase in y_titles occurs in p's lead."""
    tokens = tokenize(p.extract(intro=True, variant="plain"))
    for phrase in y_titles:
        phrase_tokens = tokenize(phrase)
        k = len(phrase_tokens)
        if k == 0:
            continue
        for i in range(len(tokens) - k + 1):
            if tokens[i:i + k] == phrase_tokens:
                return True
    return False

def contc(concept_a: str, concept_b: str) -> int:
    try:
        return 1 if lead_contains(
            pywikibot.Page(SITE, concept_a),
            get_titles(concept_b)
        ) else 0
    except pywikibot.exceptions.NoPageError:
        return 0

# -----------------------------
# Graph + PPR
# -----------------------------
def build_concept_graph(links: Dict[str, List[str]]):
    concepts = list(links.keys())
    concept_set = set(concepts)
    index = {c: i for i, c in enumerate(concepts)}

    adj_idx = []
    for c in concepts:
        outs = set(links.get(c, [])) & concept_set
        adj_idx.append(set(index[o] for o in outs))

    outdeg = np.array([len(s) for s in adj_idx], dtype=float)

    indeg = np.zeros(len(concepts), dtype=int)
    for i in range(len(concepts)):
        for j in adj_idx[i]:
            indeg[j] += 1

    return concepts, index, adj_idx, outdeg, indeg

def ppr_single_source(adj: List[set], outdeg: np.ndarray, source: int, alpha: float=0.85, iters: int=100, tol: float=1e-10) -> np.ndarray:
    n = len(adj)
    p = np.zeros(n, dtype=float)
    p[source] = 1.0

    teleport = np.zeros(n, dtype=float)
    teleport[source] = 1.0

    for _ in range(iters):
        p_new = (1 - alpha) * teleport.copy()
        # distribute probability mass
        for i in range(n):
            if outdeg[i] > 0:
                mass = alpha * (p[i] / outdeg[i])
                for j in adj[i]:
                    p_new[j] += mass
            else:
                p_new += alpha * (p[i] / n)
        if np.linalg.norm(p_new - p, 1) < tol:
            p = p_new
            break
        p = p_new

    s = p.sum()
    if s > 0:
        p /= s
    return p

def ppr_from_all(adj: List[set], outdeg: np.ndarray, alpha: float=0.85, iters: int=100, tol: float=1e-10) -> np.ndarray:
    n = len(adj)
    PPR = []
    for s in range(n):
        PPR.append(ppr_single_source(adj, outdeg, s, alpha=alpha, iters=iters, tol=tol))
    return np.vstack(PPR)

# Similarity
def build_sbert_embeddings(concepts: List[str],
                           model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'
                          ) -> Dict[str, np.ndarray]:
    model = SentenceTransformer(model_name)
    embeddings = model.encode(concepts, normalize_embeddings=True, convert_to_numpy=True)
    return {c: embeddings[i] for i, c in enumerate(concepts)}

def cos_sim_embed(a: str, b: str, embds: Dict[str, np.ndarray]) -> float:
    return float(np.dot(embds[a], embds[b]))

# scoring function
def scoring(pairs, weights):
    '''
    pairs: list of pairs to score
    weights: dict[str: float]
    '''
    concepts = set()
    for pair in pairs:
        concepts.add(pair[0])
        concepts.add(pair[1])

    # get all links
    print('Getting wikipedia links...')
    links = {c: _outlinks_all(c) for c in concepts}

    # build graph
    print('Building concept graph...')
    concepts, index, adj_idx, outdeg, indeg = build_concept_graph(links)
    PPR = ppr_from_all(adj_idx, outdeg, alpha=0.85, iters=100, tol=1e-10)

    # build concept embeddings
    sbert_embs = build_sbert_embeddings(list(concepts))
    sim_feats = np.array([cos_sim_embed(pair[0], pair[1], sbert_embs) for pair in pairs], dtype=float)
    contc_feats = np.array([contc(pair[0], pair[1]) for pair in pairs], dtype=float)

  
    def feat_ppr(a,b):
            i = index[a]; j = index[b]
            return float(PPR[i][j] - PPR[j][i])
    pprdiff = np.array([feat_ppr(a,b) for a,b in pairs], dtype=float)
    indegdiff = np.array([indeg[index[b]] - indeg[index[a]] for a,b in pairs], dtype=float)

    zsim = zscore(sim_feats)
    zcontc = zscore(contc_feats)
    zppr = zscore(pprdiff)
    zindeg = zscore(indegdiff)

    w_sim = weights['sim']
    w_contc = weights['contc']
    w_ppr = weights['ppr']
    w_indeg = weights['indeg']

    weights_sum = w_sim + w_contc + w_ppr + w_indeg
    if abs(weights_sum - 1.0) > 1e-9:
        w_sim, w_contc, w_ppr, w_indeg = (w_sim/weights_sum, w_contc/weights_sum, w_ppr/weights_sum, w_indeg/weights_sum)

    S = w_sim*zsim + w_contc*zcontc + w_ppr*zppr + w_indeg*zindeg
    return S


if __name__ == '__main__':
    pairs = [
        ('deep learning', 'machine learning'),
        ('Network security', 'computer networks'),
        ('number theory', 'databases')
    ]
    weights = {'sim': 0.25, 'contc': 0.35, 'ppr': 0.25, 'indeg': 0.15}
    S = scoring(pairs, weights)
    print(S)
    
