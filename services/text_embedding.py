# utils/embedding_matcher.py

import numpy as np
import faiss
import os
import pickle
from config.model_provider import create_embedding_model


# 进程内 embedding 缓存：顾问专长文本几乎不变，但每次匹配都重算会拖慢 20+ 秒
_EMB_CACHE: dict = {}
_EMB_CACHE_MAX = 512


def _cached_embed(text: str) -> list:
    """带缓存的 embedding（顾问专长等固定文本只算一次）"""
    key = (text or "")[:500]
    if key in _EMB_CACHE:
        return _EMB_CACHE[key]
    vec = embed_input(text)
    if len(_EMB_CACHE) >= _EMB_CACHE_MAX:
        _EMB_CACHE.clear()
    _EMB_CACHE[key] = vec
    return vec


def find_best_match_indices(text: str, candidates: list) -> list:
    """
    输入一个text和一个候选列表，通过embedding和index技术返回所有候选项的索引，按相似度从高到低排序

    降级策略：Embedding 服务不可用（如 API key 失效/网络异常）时，
    退化为关键词重合度排序，保证预约匹配流程不中断。
    """
    if not candidates:
        return []

    try:
        candidate_embs = [_cached_embed(c) for c in candidates]
        candidate_embs = np.array(candidate_embs).astype("float32")
        dimension = candidate_embs.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(candidate_embs)
        text_emb = np.array([_cached_embed(text)]).astype("float32")
        k = len(candidates)
        _, indices = index.search(text_emb, k)
        return indices[0][:k].tolist()
    except Exception as e:
        # 降级：按字符/词重合度排序（无外部依赖）
        print(f"⚠️ Embedding 匹配失败（{type(e).__name__}），降级关键词匹配")
        return _keyword_match_indices(text, candidates)


def _keyword_match_indices(text: str, candidates: list) -> list:
    """关键词重合度降级排序：命中的 2-4 字滑窗词越多，排名越靠前"""
    import re

    def tokens(s: str):
        out = set()
        s = s or ""
        for m in re.findall(r"[\u4e00-\u9fa5]{2,}", s):
            for size in (4, 3, 2):
                for i in range(len(m) - size + 1):
                    out.add(m[i:i + size])
        for m in re.findall(r"[A-Za-z]{2,}", s):
            out.add(m.lower())
        return out

    query_tokens = tokens(text)
    scored = []
    for idx, cand in enumerate(candidates):
        overlap = len(query_tokens & tokens(str(cand)))
        scored.append((overlap, idx))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [idx for _, idx in scored]


def embed_input(input_text: str, model: str = "text-embedding-ada-002",
                encoding_format: str = "float", dimensions: int = None,
                timeout: int = 600) -> list:
    embeddings = create_embedding_model()
    return embeddings.embed_query(input_text)


def save_technician_embeddings(embeddings, indices, path="data/technician_embeddings.pkl"):
    """
    保存顾问嵌入向量和索引到本地
    """
    with open(path, "wb") as f:
        pickle.dump({"embeddings": embeddings, "indices": indices}, f)


def load_technician_embeddings(path="data/technician_embeddings.pkl"):
    """
    加载本地保存的顾问嵌入向量和索引
    """
    if not os.path.exists(path):
        return None, None
    with open(path, "rb") as f:
        data = pickle.load(f)
        return data.get("embeddings"), data.get("indices")
