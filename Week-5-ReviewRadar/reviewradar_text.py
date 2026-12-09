import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

LABELS = ['negative', 'neutral', 'positive']

URL_RE = re.compile(r'https?://\S+|www\.\S+')
REPEAT_RE = re.compile(r'(.)\1{2,}')
PUNCT_RE = re.compile(r'[^\w\s]')
SPACE_RE = re.compile(r'\s+')

ROMAN_URDU_NORM = {
    'achha': 'acha', 'accha': 'acha', 'achaa': 'acha',
    'bohat': 'bahut', 'bohot': 'bahut', 'bohut': 'bahut', 'buhat': 'bahut',
    'bht': 'bahut', 'bhut': 'bahut',
    'nahin': 'nahi', 'nhi': 'nahi', 'nahee': 'nahi',
    'hy': 'hai', 'hay': 'hai',
    'thik': 'theek', 'thk': 'theek',
    'mehngi': 'mehnga', 'mehangi': 'mehnga',
    'kharaab': 'kharab',
    'ghatia': 'ghatiya', 'ghatya': 'ghatiya',
    'behtreen': 'behtareen', 'behtarin': 'behtareen', 'behtrin': 'behtareen',
}

NEGATION_EN = { 'nor', 'never', 'none', 'neither', 'without'}
RU_STOP = {'hai', 'hain', 'ka', 'ki', 'ke', 'ko', 'ne', 'ye', 'yeh', 'mein', 'main',
           'se', 'ho', 'tha', 'thi', 'aur', 'ya', 'koi', 'ek', 'to', 'bhi', 'hi',
           'kar', 'kya', 'ha', 'wo'}
DOMAIN_STOP = {'product', 'products', 'stars', 'star', 'item', 'review', 'reviews',
               'just', 'small', 'buy', 'bought', 'order', 'ordered', 'allah'}
KEYWORD_STOP = sorted((set(ENGLISH_STOP_WORDS) - NEGATION_EN) | RU_STOP | DOMAIN_STOP)


def _norm_token(tok):
    core = tok.strip('.,!?;:"\'()').lower()
    return ROMAN_URDU_NORM.get(core, tok)


def light_clean(text):
    if not isinstance(text, str):
        return ''
    s = URL_RE.sub(' ', text)
    s = REPEAT_RE.sub(r'\1\1', s)
    return ' '.join(_norm_token(t) for t in s.split())


def clean_text(text):
    s = PUNCT_RE.sub(' ', light_clean(text).lower())
    return SPACE_RE.sub(' ', s).strip()


def clean_batch(xs):
    return [clean_text(x) for x in xs]


def top_keywords(texts, k=10):
    texts = [t for t in texts if isinstance(t, str) and t.strip()]
    if len(texts) < 3:
        return []
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000,
                          stop_words=KEYWORD_STOP, sublinear_tf=True)
    try:
        X = vec.fit_transform(texts)
    except ValueError:
        return []
    scores = np.asarray(X.mean(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    return [terms[i] for i in scores.argsort()[::-1][:k]]
