"""
analyzer.py - AI vs Human Writing Style Analysis
Temel analiz fonksiyonları: vocabulary, n-gram, readability
"""

import re
import numpy as np
import pandas as pd
from collections import Counter
import textstat

# Yaygın İngilizce stop words (n-gram analizinde filtrelenecek)
STOPWORDS = {
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'could', 'should', 'may', 'might', 'must', 'can', 'this', 'that',
    'these', 'those', 'i', 'we', 'you', 'he', 'she', 'it', 'they',
    'my', 'your', 'his', 'her', 'its', 'our', 'their', 'not', 'no',
    'so', 'if', 'as', 'up', 'out', 'about', 'into', 'which', 'who',
    'what', 'when', 'where', 'how', 'also', 'more', 'than', 'such',
    'its', 'while', 'however', 'they', 'them', 'their', 'there'
}


def tokenize(text):
    """Metni küçük harfe çevirip kelimelere ayırır."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # noktalama kaldır
    return text.split()


def vocabulary_richness(text):
    """
    Kelime zenginliği metrikleri hesaplar:
    - word_count: toplam kelime sayısı
    - unique_words: benzersiz kelime sayısı
    - ttr: Type-Token Ratio (benzersiz/toplam) — ne kadar yüksek = daha zengin
    - avg_word_length: ortalama kelime uzunluğu
    """
    words = tokenize(text)
    if not words:
        return None

    unique = set(words)
    ttr = len(unique) / len(words)
    avg_len = np.mean([len(w) for w in words])

    return {
        'word_count': len(words),
        'unique_words': len(unique),
        'ttr': round(ttr, 4),
        'avg_word_length': round(avg_len, 4)
    }


def get_ngrams(texts, n=2, top_k=15):
    """
    Bir metin listesinden en sık geçen n-gramları döndürür.
    Stop words filtrelenir, daha anlamlı sonuçlar için.
    """
    all_ngrams = []
    for text in texts:
        # Stop words ve kısa kelimeleri filtrele
        words = [w for w in tokenize(text) if w not in STOPWORDS and len(w) > 2]
        # n-gram oluştur
        ngrams = [' '.join(words[i:i+n]) for i in range(len(words) - n + 1)]
        all_ngrams.extend(ngrams)

    return Counter(all_ngrams).most_common(top_k)


def readability_metrics(text):
    """
    Okunabilirlik skorları hesaplar:
    - flesch_reading_ease: yüksek = kolay okunur (0-100)
    - flesch_kincaid_grade: ABD okul sınıfı seviyesi
    - avg_sentence_length: cümle başına ortalama kelime
    - sentence_count: toplam cümle sayısı
    """
    try:
        return {
            'flesch_reading_ease': textstat.flesch_reading_ease(text),
            'flesch_kincaid_grade': textstat.flesch_kincaid_grade(text),
            'avg_sentence_length': textstat.avg_sentence_length(text),
            'sentence_count': textstat.sentence_count(text)
        }
    except Exception:
        return None


def analyze_dataset(df, sample_size=500):
    """
    Dataset'ten örnek alıp tüm analizleri çalıştırır.
    Her sınıftan eşit sayıda örnek alınır (dengeli karşılaştırma).
    """
    # Her sınıftan eşit örnek al
    n_human = min(sample_size, len(df[df['generated'] == 0]))
    n_ai = min(sample_size, len(df[df['generated'] == 1]))

    human_df = df[df['generated'] == 0].sample(n_human, random_state=42)
    ai_df = df[df['generated'] == 1].sample(n_ai, random_state=42)

    results = {}

    # 1. Vocabulary Richness
    human_vocab = [vocabulary_richness(t) for t in human_df['text']]
    ai_vocab = [vocabulary_richness(t) for t in ai_df['text']]

    results['human_vocab'] = pd.DataFrame([v for v in human_vocab if v])
    results['ai_vocab'] = pd.DataFrame([v for v in ai_vocab if v])

    # 2. N-gram Patterns
    results['human_bigrams'] = get_ngrams(human_df['text'].tolist(), n=2, top_k=15)
    results['ai_bigrams'] = get_ngrams(ai_df['text'].tolist(), n=2, top_k=15)
    results['human_trigrams'] = get_ngrams(human_df['text'].tolist(), n=3, top_k=15)
    results['ai_trigrams'] = get_ngrams(ai_df['text'].tolist(), n=3, top_k=15)

    # 3. Readability Scores
    human_read = [readability_metrics(t) for t in human_df['text']]
    ai_read = [readability_metrics(t) for t in ai_df['text']]

    results['human_read'] = pd.DataFrame([r for r in human_read if r])
    results['ai_read'] = pd.DataFrame([r for r in ai_read if r])

    return results
