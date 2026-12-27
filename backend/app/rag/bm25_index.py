from __future__ import annotations

import re
from typing import Sequence

import jieba
from rank_bm25 import BM25Okapi

from app.rag.schemas import KBChunk

for _term in (
    "周一闭馆",
    "周二闭馆",
    "灵隐寺",
    "飞来峰",
    "法喜寺",
    "雷峰塔",
    "拙政园",
    "苏州博物馆",
    "南京博物院",
    "中山陵",
    "总统府",
    "大熊猫繁育研究基地",
    "兵马俑",
    "大唐不夜城",
    "鼓浪屿",
    "橘子洲",
    "岳麓山",
    "湖南博物院",
    "故宫博物院",
    "外滩",
    "武康路",
    "水上巴士",
    "香花券",
):
    jieba.add_word(_term)

_STOPWORDS = {"的", "了", "和", "与", "在", "去", "是", "有", "及", "或", "我", "想", "要", "一个", "一下"}


def tokenize_chinese(text: str) -> list[str]:
    cleaned = re.sub(r"[^\u4e00-\u9fff0-9a-zA-Z]+", " ", text.lower())
    words = [w.strip() for w in jieba.lcut_for_search(cleaned) if w.strip() and w.strip() not in _STOPWORDS]
    return words or [cleaned.strip() or "travel"]


class BM25Retriever:
    """Jieba + BM25Okapi lexical retriever synchronized with knowledge base chunks."""

    def __init__(self) -> None:
        self._chunks: list[KBChunk] = []
        self._corpus_tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def size(self) -> int:
        return len(self._chunks)

    def build(self, chunks: Sequence[KBChunk]) -> None:
        self._chunks = list(chunks)
        if not self._chunks:
            self._bm25 = None
            return
        self._corpus_tokens = [
            tokenize_chinese(f"{c.city} {c.title} {c.section} {' '.join(c.tags)} {c.content}")
            for c in self._chunks
        ]
        self._bm25 = BM25Okapi(self._corpus_tokens)

    def search(self, query: str, top_k: int = 10, city: str = "") -> list[tuple[KBChunk, float]]:
        if self._bm25 is None or not self._chunks:
            return []
        q_tokens = tokenize_chinese(query)
        scores = self._bm25.get_scores(q_tokens)

        paired: list[tuple[KBChunk, float]] = []
        for chunk, raw_score in zip(self._chunks, scores):
            if city and chunk.city != city:
                continue
            score = float(raw_score)
            if score > 0:
                paired.append((chunk, score))

        if not paired and city:
            for chunk, raw_score in zip(self._chunks, scores):
                if float(raw_score) > 0:
                    paired.append((chunk, float(raw_score)))

        paired.sort(key=lambda item: item[1], reverse=True)
        return paired[:top_k]


bm25_retriever = BM25Retriever()
