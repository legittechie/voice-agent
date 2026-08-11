"""Hybrid FAQ retrieval for Track A (lexical BM25 + Qdrant dense + CE re-rank).

Embedder: FastEmbed only (deliberate). Never query this collection with Mem0's
HF MiniLM vectors — collections are not cross-comparable.

Pipeline: semantic cache → parallel BM25+Qdrant → two-level confidence gate →
optional cross-encoder re-rank (cap 20) → grounded ok/miss payload.

Score mapping (0–1 confidence):
- Dense (sem): Qdrant cosine similarity (already ~0–1).
- Lexical (lex): BM25_raw / (BM25_raw + MEMORY_FAQ_BM25_NORM_K), default k=2.0.
- Re-rank: sigmoid(cross-encoder logit).

Lexical preprocess (before rank_bm25 BM25Okapi — scoring unchanged):
- Latin text: NLTK English stopwords + Snowball English stemmer.
- Devanagari text: indic-nlp-library trivial_tokenize(hi) + vendored Hindi
  stop list (data/faq/hindi_stopwords.txt). No iNLTK (torch/darwin clash).
Restart bot to rebuild the in-memory BM25 index after preprocess changes;
MEMORY_FAQ_REBUILD is not required for lexical-only changes.

Gates: accept only if lex >= HIGH, or (sem >= HIGH and lex >= LEX_FLOOR), or
sem >= SEM_ONLY_HIGH. Otherwise [LOW, …) escalates to re-rank; below LOW → miss.

Seed strategy: upsert-by-id from data/faq/schemes.en.json + schemes.hi.json
(paired base_id + lang). Dense default: paraphrase-multilingual-MiniLM-L12-v2.
Set MEMORY_FAQ_REBUILD=1 once after embedder/corpus changes to delete+recreate
and invalidate FAQ cache.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from loguru import logger

from voice_agent.settings import PROJECT_ROOT

DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"
DEFAULT_COLLECTION = "voice_faq"
DEFAULT_FAQ_DIR = PROJECT_ROOT / "data" / "faq"
DEFAULT_FAQ_EN_PATH = DEFAULT_FAQ_DIR / "schemes.en.json"
DEFAULT_FAQ_HI_PATH = DEFAULT_FAQ_DIR / "schemes.hi.json"
DEFAULT_HINDI_STOPWORDS_PATH = DEFAULT_FAQ_DIR / "hindi_stopwords.txt"
# Legacy single-file path (retired) — kept only for explicit override tests.
DEFAULT_FAQ_PATH = DEFAULT_FAQ_EN_PATH
DEFAULT_FASTEMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
VECTOR_SIZE = 384
DEFAULT_SCORE_THRESHOLD = 0.55
DEFAULT_GATE_HIGH = 0.55
DEFAULT_GATE_LOW = 0.35
# Reject semantic-only "nearest scheme" hits unless lexical support or very strong sem.
DEFAULT_LEX_FLOOR = 0.18
DEFAULT_SEM_ONLY_HIGH = 0.78
DEFAULT_BM25_NORM_K = 2.0
DEFAULT_RERANK_CAP = 20
DEFAULT_CACHE_SIM = 0.92
DEFAULT_CACHE_TTL_S = 86400
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CACHE_KEY_PREFIX = "va:faq:cache:"
CACHE_INDEX_KEY = "va:faq:cache:index"
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_LATIN_TOKEN_RE = re.compile(r"[a-z0-9₹]+", flags=re.IGNORECASE)
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", flags=re.UNICODE)

_client = None
_embedder = None
_embedder_model_name: str | None = None
_bm25 = None
_bm25_docs: list[dict[str, Any]] = []
_docs_by_id: dict[str, dict[str, Any]] = {}
_cross_encoder = None
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="faq")
_lex_preprocess_ready = False
_en_stopwords: set[str] = set()
_hi_stopwords: set[str] = set()
_en_stemmer = None


def faq_embed_model() -> str:
    return (
        os.getenv("MEMORY_FAQ_EMBED_MODEL", DEFAULT_FASTEMBED_MODEL).strip()
        or DEFAULT_FASTEMBED_MODEL
    )


# Back-compat alias used in logs/tests.
FASTEMBED_MODEL = DEFAULT_FASTEMBED_MODEL


def qdrant_url() -> str:
    return os.getenv("QDRANT_URL", DEFAULT_QDRANT_URL).strip() or DEFAULT_QDRANT_URL


def faq_collection() -> str:
    return (
        os.getenv("MEMORY_FAQ_COLLECTION", DEFAULT_COLLECTION).strip() or DEFAULT_COLLECTION
    )


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)).strip() or default)
    except ValueError:
        return default


def faq_score_threshold() -> float:
    """Legacy alias → high gate (accept threshold)."""
    return faq_gate_high()


def faq_gate_high() -> float:
    raw = os.getenv("MEMORY_FAQ_GATE_HIGH", "").strip()
    if not raw:
        raw = os.getenv("MEMORY_FAQ_SCORE_THRESHOLD", str(DEFAULT_GATE_HIGH)).strip()
    try:
        return max(0.0, min(1.0, float(raw or DEFAULT_GATE_HIGH)))
    except ValueError:
        return DEFAULT_GATE_HIGH


def faq_gate_low() -> float:
    try:
        v = float(os.getenv("MEMORY_FAQ_GATE_LOW", str(DEFAULT_GATE_LOW)).strip() or DEFAULT_GATE_LOW)
        return max(0.0, min(1.0, v))
    except ValueError:
        return DEFAULT_GATE_LOW


def faq_lex_floor() -> float:
    """Minimum lexical score required alongside a mid-range semantic hit."""
    return max(0.0, min(1.0, _env_float("MEMORY_FAQ_LEX_FLOOR", DEFAULT_LEX_FLOOR)))


def faq_sem_only_high() -> float:
    """Semantic-only accept bar (no lexical support). Higher than GATE_HIGH."""
    return max(0.0, min(1.0, _env_float("MEMORY_FAQ_SEM_ONLY_HIGH", DEFAULT_SEM_ONLY_HIGH)))


def passes_high_accept(lex_conf: float, sem_conf: float) -> bool:
    """True when first-stage scores are strong enough to ground a spoken answer.

    ``overall = max(lex, sem) >= GATE_HIGH`` alone is not enough: a mid semantic
    score with ~0 lexical overlap often picks the nearest unrelated scheme.
    """
    high = faq_gate_high()
    lex_floor = faq_lex_floor()
    sem_only = faq_sem_only_high()
    if lex_conf >= high:
        return True
    if sem_conf >= sem_only:
        return True
    if sem_conf >= high and lex_conf >= lex_floor:
        return True
    return False


def faq_bm25_norm_k() -> float:
    return max(0.1, _env_float("MEMORY_FAQ_BM25_NORM_K", DEFAULT_BM25_NORM_K))


def faq_rerank_cap() -> int:
    try:
        return max(1, min(50, int(os.getenv("MEMORY_FAQ_RERANK_CAP", str(DEFAULT_RERANK_CAP)))))
    except ValueError:
        return DEFAULT_RERANK_CAP


def faq_cache_sim() -> float:
    return max(0.0, min(1.0, _env_float("MEMORY_FAQ_CACHE_SIM", DEFAULT_CACHE_SIM)))


def faq_cache_ttl_s() -> int:
    try:
        return max(60, int(os.getenv("MEMORY_FAQ_CACHE_TTL_S", str(DEFAULT_CACHE_TTL_S))))
    except ValueError:
        return DEFAULT_CACHE_TTL_S


def _stable_point_id(doc_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"voice-faq:{doc_id}"))


def get_qdrant_client():
    global _client
    if _client is None:
        from qdrant_client import QdrantClient

        _client = QdrantClient(
            url=qdrant_url(),
            prefer_grpc=False,
            timeout=30,
            check_compatibility=False,
        )
    return _client


def get_embedder():
    global _embedder, _embedder_model_name
    name = faq_embed_model()
    if _embedder is None or _embedder_model_name != name:
        from fastembed import TextEmbedding

        _embedder = TextEmbedding(model_name=name)
        _embedder_model_name = name
        logger.info("memory_faq_embedder_ready model={} dim={}", name, VECTOR_SIZE)
    return _embedder


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedder()
    return [list(vec) for vec in model.embed(texts)]


def require_qdrant() -> None:
    client = get_qdrant_client()
    try:
        client.get_collections()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Qdrant not reachable at {qdrant_url()} ({exc}). "
            "Start: docker compose up -d"
        ) from exc


def _ensure_collection(*, rebuild: bool) -> None:
    from qdrant_client.http import models as qm

    client = get_qdrant_client()
    name = faq_collection()
    existing = {c.name for c in client.get_collections().collections}
    if rebuild and name in existing:
        client.delete_collection(name)
        existing.discard(name)
        logger.info("memory_faq_rebuild deleted collection={}", name)
    if name not in existing:
        client.create_collection(
            collection_name=name,
            vectors_config=qm.VectorParams(size=VECTOR_SIZE, distance=qm.Distance.COSINE),
        )
        logger.info("memory_faq_collection_created name={} dim={}", name, VECTOR_SIZE)


def _normalize_pack_row(row: dict[str, Any], *, default_lang: str, source: Path) -> dict[str, Any]:
    base_id = str(row.get("base_id") or row.get("id") or "").strip()
    lang = str(row.get("lang") or default_lang).strip().lower()
    if lang not in ("en", "hi"):
        raise RuntimeError(f"FAQ row bad lang={lang!r} in {source}: {row!r}")
    if not base_id or not row.get("answer"):
        raise RuntimeError(f"FAQ row missing base_id/answer in {source}: {row!r}")
    doc_id = f"{base_id}__{lang}"
    return {
        "id": doc_id,
        "base_id": base_id,
        "lang": lang,
        "title": row.get("title") or "",
        "question": row.get("question") or "",
        "answer": row.get("answer") or "",
        "keywords": list(row.get("keywords") or []),
    }


def load_faq_docs(path: Path | None = None) -> list[dict[str, Any]]:
    """Load EN+HI policy packs (or a single explicit path for tests)."""
    if path is not None:
        if not path.exists():
            raise RuntimeError(f"FAQ seed file missing: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not data:
            raise RuntimeError(f"FAQ seed empty or invalid: {path}")
        default_lang = "hi" if path.name.endswith(".hi.json") else "en"
        docs = [_normalize_pack_row(row, default_lang=default_lang, source=path) for row in data]
    else:
        packs = [
            (DEFAULT_FAQ_EN_PATH, "en"),
            (DEFAULT_FAQ_HI_PATH, "hi"),
        ]
        docs = []
        for pack_path, default_lang in packs:
            if not pack_path.exists():
                raise RuntimeError(f"FAQ seed file missing: {pack_path}")
            data = json.loads(pack_path.read_text(encoding="utf-8"))
            if not isinstance(data, list) or not data:
                raise RuntimeError(f"FAQ seed empty or invalid: {pack_path}")
            docs.extend(
                _normalize_pack_row(row, default_lang=default_lang, source=pack_path)
                for row in data
            )

    by_id: dict[str, dict[str, Any]] = {}
    for doc in docs:
        if doc["id"] in by_id:
            raise RuntimeError(f"Duplicate FAQ id={doc['id']}")
        by_id[doc["id"]] = doc
    global _docs_by_id
    _docs_by_id = by_id
    return docs


def _doc_lex_text(doc: dict[str, Any]) -> str:
    return " ".join(
        [
            str(doc.get("title") or ""),
            str(doc.get("question") or ""),
            " ".join(doc.get("keywords") or []),
            str(doc.get("answer") or ""),
        ]
    ).strip()


def _nltk_data_dir() -> Path:
    override = os.getenv("NLTK_DATA", "").strip()
    if override:
        return Path(override).expanduser()
    return PROJECT_ROOT / "data" / "nltk_data"


def _download_nltk_corpora_zip(resource: str, data_dir: Path) -> bool:
    """Fetch NLTK corpora zip via certifi SSL (macOS python.org often lacks certs)."""
    import ssl
    import urllib.request
    import zipfile
    from io import BytesIO

    try:
        import certifi
    except ImportError:
        certifi = None  # type: ignore[assignment]

    url = (
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/"
        f"corpora/{resource}.zip"
    )
    ctx = (
        ssl.create_default_context(cafile=certifi.where())
        if certifi is not None
        else ssl.create_default_context()
    )
    try:
        with urllib.request.urlopen(url, context=ctx, timeout=120) as resp:
            blob = resp.read()
    except Exception as exc:  # noqa: BLE001
        logger.warning("nltk_corpora_zip_failed resource={} err={}", resource, exc)
        return False

    corpora = data_dir / "corpora"
    corpora.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BytesIO(blob)) as zf:
        zf.extractall(corpora)
    return (corpora / resource).exists() or (corpora / f"{resource}.zip").exists()


def ensure_nltk_stopwords() -> Path:
    """Ensure NLTK English stopwords corpus under data/nltk_data. Fail closed."""
    import nltk

    data_dir = _nltk_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    data_dir_str = str(data_dir)
    if data_dir_str not in nltk.data.path:
        nltk.data.path.insert(0, data_dir_str)

    try:
        nltk.data.find("corpora/stopwords")
        return data_dir
    except LookupError:
        pass

    logger.info("nltk_stopwords_download starting dir={}", data_dir_str)
    ok = _download_nltk_corpora_zip("stopwords", data_dir)
    if not ok:
        ok = bool(nltk.download("stopwords", download_dir=data_dir_str, quiet=True))
    if not ok:
        raise RuntimeError(
            "Failed to download NLTK stopwords (required for FAQ BM25 English preprocess). "
            "Check network/SSL, then retry bot startup."
        )
    nltk.data.find("corpora/stopwords")
    logger.info("nltk_stopwords_ready path={}", data_dir_str)
    return data_dir


def _load_hindi_stopwords(path: Path | None = None) -> set[str]:
    stop_path = path or DEFAULT_HINDI_STOPWORDS_PATH
    if not stop_path.is_file():
        raise RuntimeError(
            f"Hindi stopwords file missing: {stop_path}. "
            "Required for FAQ BM25 Devanagari preprocess."
        )
    out: set[str] = set()
    for line in stop_path.read_text(encoding="utf-8").splitlines():
        token = line.strip()
        if not token or token.startswith("#"):
            continue
        out.add(token)
    if "को" not in out:
        raise RuntimeError(
            f"Hindi stopwords file {stop_path} must include को (connector false-hit fix)."
        )
    return out


def ensure_lex_preprocess() -> None:
    """Lazy-init English + Hindi lexical preprocess. Fail closed on missing deps/data."""
    global _lex_preprocess_ready, _en_stopwords, _hi_stopwords, _en_stemmer
    if _lex_preprocess_ready:
        return

    ensure_nltk_stopwords()
    from nltk.corpus import stopwords
    from nltk.stem import SnowballStemmer

    try:
        from indicnlp.tokenize.indic_tokenize import trivial_tokenize  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "indic-nlp-library is required for Hindi FAQ BM25 tokenize. "
            "Install: pip install indic-nlp-library"
        ) from exc

    _en_stopwords = set(stopwords.words("english"))
    _hi_stopwords = _load_hindi_stopwords()
    _en_stemmer = SnowballStemmer("english")
    _lex_preprocess_ready = True
    logger.info(
        "memory_faq_lex_preprocess_ready en_stops={} hi_stops={} stemmer=snowball_english "
        "hi_tokenize=indic_trivial",
        len(_en_stopwords),
        len(_hi_stopwords),
    )


def _lexical_tokens_english(text: str) -> list[str]:
    ensure_lex_preprocess()
    assert _en_stemmer is not None
    tokens: list[str] = []
    for raw in _LATIN_TOKEN_RE.findall((text or "").lower()):
        if not raw or raw in _en_stopwords:
            continue
        stemmed = _en_stemmer.stem(raw)
        if stemmed and stemmed not in _en_stopwords:
            tokens.append(stemmed)
    return tokens


def _lexical_tokens_hindi(text: str) -> list[str]:
    ensure_lex_preprocess()
    from indicnlp.tokenize.indic_tokenize import trivial_tokenize

    tokens: list[str] = []
    for raw in trivial_tokenize(text or "", lang="hi"):
        tok = (raw or "").strip()
        if not tok or _PUNCT_ONLY_RE.match(tok):
            continue
        # Latin fragments inside Hindi text: still apply EN stop+stem.
        if _LATIN_TOKEN_RE.fullmatch(tok):
            low = tok.lower()
            if low in _en_stopwords:
                continue
            assert _en_stemmer is not None
            stemmed = _en_stemmer.stem(low)
            if stemmed and stemmed not in _en_stopwords:
                tokens.append(stemmed)
            continue
        if tok in _hi_stopwords:
            continue
        tokens.append(tok)
    return tokens


def _lexical_tokens(text: str) -> list[str]:
    """Hybrid BM25 tokens: Devanagari → Indic tokenize + HI stops; else EN stop+stem."""
    raw = text or ""
    if _DEVANAGARI_RE.search(raw):
        return _lexical_tokens_hindi(raw)
    return _lexical_tokens_english(raw)


def _tokenize(text: str) -> list[str]:
    """Back-compat alias for BM25 index/query preprocess."""
    return _lexical_tokens(text)


def _norm_bm25(raw: float) -> float:
    k = faq_bm25_norm_k()
    if raw <= 0:
        return 0.0
    return float(raw / (raw + k))


def _normalize_preferred_lang(lang: str | None) -> str | None:
    if not lang:
        return None
    value = str(lang).strip().lower()
    if value in ("hi", "en"):
        return value
    return None


def _prefer_lang_best(
    best: dict[str, Any] | None,
    *,
    preferred_lang: str | None,
    candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Prefer LanguageManager language pack; sibling-swap answer when needed."""
    if not best:
        return best
    pref = _normalize_preferred_lang(preferred_lang)
    if not pref:
        return best

    base_id = str(best.get("base_id") or "").strip()
    if str(best.get("lang") or "") == pref:
        out = dict(best)
        out["lang_selected"] = "exact"
        return out

    same_lang = [c for c in candidates if str(c.get("lang") or "") == pref]
    if base_id:
        same_base = [c for c in same_lang if str(c.get("base_id") or "") == base_id]
        pool = same_base or same_lang
    else:
        pool = same_lang
    if pool:
        picked = max(pool, key=lambda c: float(c.get("score") or 0.0))
        out = dict(best)
        for key in ("doc_id", "title", "question", "answer", "lang", "base_id"):
            if key in picked:
                out[key] = picked[key]
        out["lang_selected"] = "candidate"
        return out

    if base_id:
        sibling = _docs_by_id.get(f"{base_id}__{pref}")
        if sibling is None and not _docs_by_id:
            # Ensure packs loaded for sibling lookup
            try:
                load_faq_docs()
                sibling = _docs_by_id.get(f"{base_id}__{pref}")
            except Exception:
                sibling = None
        if sibling:
            out = dict(best)
            out["doc_id"] = sibling["id"]
            out["base_id"] = sibling["base_id"]
            out["lang"] = sibling["lang"]
            out["title"] = sibling.get("title") or ""
            out["question"] = sibling.get("question") or ""
            out["answer"] = sibling.get("answer") or ""
            out["lang_selected"] = "sibling"
            return out
    return best


def _sigmoid(x: float) -> float:
    # numerically stable-ish
    if x >= 20:
        return 1.0
    if x <= -20:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0 or nb <= 0:
        return 0.0
    return float(dot / (math.sqrt(na) * math.sqrt(nb)))


def build_bm25_index(docs: list[dict[str, Any]] | None = None) -> int:
    """Build in-process BM25 over FAQ corpus. Returns doc count."""
    global _bm25, _bm25_docs
    from rank_bm25 import BM25Okapi

    ensure_lex_preprocess()
    _bm25_docs = list(docs if docs is not None else load_faq_docs())
    corpus = [_lexical_tokens(_doc_lex_text(d)) for d in _bm25_docs]
    _bm25 = BM25Okapi(corpus)
    logger.info("memory_faq_bm25_ready docs={}", len(_bm25_docs))
    return len(_bm25_docs)


def _ensure_bm25() -> None:
    if _bm25 is None or not _bm25_docs:
        build_bm25_index()


def warm_reranker() -> None:
    """Load cross-encoder at startup (beside FAQ seed)."""
    global _cross_encoder
    if _cross_encoder is not None:
        return
    from sentence_transformers import CrossEncoder

    started = time.perf_counter()
    _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
    logger.info(
        "memory_faq_reranker_warm model={} latency_ms={:.0f}",
        CROSS_ENCODER_MODEL,
        (time.perf_counter() - started) * 1000,
    )


def get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        warm_reranker()
    return _cross_encoder


def invalidate_faq_cache() -> int:
    """Delete Redis semantic FAQ cache entries. Returns keys removed."""
    try:
        from voice_agent.memory_session import require_redis

        client = require_redis()
        members = list(client.smembers(CACHE_INDEX_KEY) or [])
        removed = 0
        if members:
            removed = int(client.delete(*members) or 0)
        client.delete(CACHE_INDEX_KEY)
        # sweep any leftover prefix keys
        for key in client.scan_iter(match=f"{CACHE_KEY_PREFIX}*", count=200):
            client.delete(key)
            removed += 1
        logger.info("memory_faq_cache_invalidated removed≈{}", removed)
        return removed
    except Exception as exc:  # noqa: BLE001
        logger.warning("memory_faq_cache_invalidate_failed err={}", exc)
        return 0


def _cache_lookup(query: str, query_vec: list[float]) -> dict[str, Any] | None:
    try:
        from voice_agent.memory_session import require_redis

        client = require_redis()
        members = list(client.smembers(CACHE_INDEX_KEY) or [])
        if not members:
            return None
        threshold = faq_cache_sim()
        best_sim = -1.0
        best: dict[str, Any] | None = None
        for key in members:
            raw = client.get(key)
            if not raw:
                client.srem(CACHE_INDEX_KEY, key)
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue
            embed = entry.get("embed") or []
            if not isinstance(embed, list) or len(embed) != len(query_vec):
                continue
            sim = _cosine(query_vec, [float(x) for x in embed])
            if sim > best_sim:
                best_sim = sim
                best = entry
        if best is not None and best_sim >= threshold and best.get("answer"):
            return {
                "status": "ok",
                "query": query,
                "answer": best["answer"],
                "doc_id": best.get("doc_id") or "",
                "confidence": round(float(best_sim), 4),
                "source": "cache",
                "retrieval_path": "cache",
                "faq_path": "cache",
                "faq_lex_score": 0.0,
                "faq_sem_score": 0.0,
                "faq_overall": round(float(best_sim), 4),
                "faq_failure_class": "",
                "cache_sim": round(float(best_sim), 4),
            }
    except Exception as exc:  # noqa: BLE001
        logger.debug("memory_faq_cache_lookup_skip err={}", exc)
    return None


def _cache_store(
    query: str,
    query_vec: list[float],
    *,
    answer: str,
    doc_id: str,
    base_id: str = "",
    lang: str = "",
) -> None:
    try:
        from voice_agent.memory_session import require_redis

        client = require_redis()
        digest = hashlib.sha256(
            (query.strip().lower() + "|" + doc_id).encode("utf-8")
        ).hexdigest()[:24]
        key = f"{CACHE_KEY_PREFIX}{digest}"
        payload = {
            "query": query,
            "embed": [float(x) for x in query_vec],
            "answer": answer,
            "doc_id": doc_id,
            "base_id": base_id,
            "lang": lang,
            "ts": time.time(),
        }
        ttl = faq_cache_ttl_s()
        client.set(key, json.dumps(payload), ex=ttl)
        client.sadd(CACHE_INDEX_KEY, key)
        client.expire(CACHE_INDEX_KEY, ttl)
    except Exception as exc:  # noqa: BLE001
        logger.debug("memory_faq_cache_store_skip err={}", exc)


def seed_faq(*, path: Path | None = None) -> int:
    """Upsert FAQ docs by stable id. Returns number of points upserted."""
    from qdrant_client.http import models as qm

    rebuild = os.getenv("MEMORY_FAQ_REBUILD", "0").strip() in ("1", "true", "yes")
    require_qdrant()
    _ensure_collection(rebuild=rebuild)
    docs = load_faq_docs(path)
    texts = [
        " ".join(
            [
                str(d.get("title") or ""),
                str(d.get("question") or ""),
                str(d.get("answer") or ""),
                " ".join(d.get("keywords") or []),
            ]
        ).strip()
        for d in docs
    ]
    vectors = embed_texts(texts)
    points = []
    for doc, vec in zip(docs, vectors, strict=True):
        points.append(
            qm.PointStruct(
                id=_stable_point_id(str(doc["id"])),
                vector=vec,
                payload={
                    "doc_id": doc["id"],
                    "base_id": doc.get("base_id") or "",
                    "lang": doc.get("lang") or "",
                    "title": doc.get("title") or "",
                    "question": doc.get("question") or "",
                    "answer": doc.get("answer") or "",
                    "keywords": doc.get("keywords") or [],
                },
            )
        )
    get_qdrant_client().upsert(collection_name=faq_collection(), points=points)
    build_bm25_index(docs)
    if rebuild:
        invalidate_faq_cache()
        logger.info("memory_faq_rebuild done — set MEMORY_FAQ_REBUILD=0 for next starts")
    logger.info(
        "memory_faq_seeded collection={} count={} embedder=fastembed model={}",
        faq_collection(),
        len(points),
        faq_embed_model(),
    )
    return len(points)


def _bm25_search(query: str, *, top_k: int = 10) -> list[dict[str, Any]]:
    _ensure_bm25()
    assert _bm25 is not None
    tokens = _lexical_tokens(query)
    if not tokens:
        return []
    scores = _bm25.get_scores(tokens)
    ranked = sorted(enumerate(scores), key=lambda x: float(x[1]), reverse=True)[:top_k]
    hits: list[dict[str, Any]] = []
    for idx, raw in ranked:
        raw_f = float(raw)
        if raw_f <= 0:
            continue
        doc = _bm25_docs[idx]
        hits.append(
            {
                "doc_id": doc["id"],
                "base_id": doc.get("base_id") or "",
                "lang": doc.get("lang") or "",
                "title": doc.get("title") or "",
                "question": doc.get("question") or "",
                "answer": doc.get("answer") or "",
                "score": _norm_bm25(raw_f),
                "raw_score": raw_f,
                "method": "lexical",
            }
        )
    return hits


def _dense_search(query_vec: list[float], *, top_k: int = 10) -> list[dict[str, Any]]:
    response = get_qdrant_client().query_points(
        collection_name=faq_collection(),
        query=query_vec,
        limit=max(1, top_k),
        with_payload=True,
    )
    hits: list[dict[str, Any]] = []
    for h in response.points:
        payload = h.payload or {}
        hits.append(
            {
                "doc_id": payload.get("doc_id"),
                "base_id": payload.get("base_id") or "",
                "lang": payload.get("lang") or "",
                "title": payload.get("title") or "",
                "question": payload.get("question") or "",
                "answer": payload.get("answer") or "",
                "score": float(h.score or 0.0),
                "method": "dense",
            }
        )
    return hits


def _merge_candidates(
    lex_hits: list[dict[str, Any]],
    sem_hits: list[dict[str, Any]],
    *,
    cap: int,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for hit in lex_hits + sem_hits:
        doc_id = str(hit.get("doc_id") or "")
        if not doc_id:
            continue
        prev = by_id.get(doc_id)
        if prev is None or float(hit.get("score") or 0) > float(prev.get("score") or 0):
            by_id[doc_id] = dict(hit)
        else:
            # keep best score but note both methods saw it
            methods = {prev.get("method"), hit.get("method")}
            prev["methods"] = sorted(m for m in methods if m)
    merged = sorted(by_id.values(), key=lambda h: float(h.get("score") or 0), reverse=True)
    return merged[:cap]


def _rerank(query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not candidates:
        return []
    ce = get_cross_encoder()
    pairs = [(query, str(c.get("answer") or c.get("question") or "")) for c in candidates]
    scores = ce.predict(pairs)
    out: list[dict[str, Any]] = []
    for cand, raw in zip(candidates, scores, strict=True):
        row = dict(cand)
        raw_f = float(raw)
        row["rerank_raw"] = raw_f
        row["score"] = _sigmoid(raw_f)
        row["method"] = "rerank"
        out.append(row)
    out.sort(key=lambda h: float(h.get("score") or 0), reverse=True)
    return out


def _rrf_pick(
    lex_hits: list[dict[str, Any]],
    sem_hits: list[dict[str, Any]],
    *,
    k: int = 60,
) -> dict[str, Any] | None:
    """Reciprocal-rank fusion over first-stage lists (better than raw max when methods disagree)."""
    scores: dict[str, float] = {}
    docs: dict[str, dict[str, Any]] = {}
    for rank, hit in enumerate(lex_hits):
        doc_id = str(hit.get("doc_id") or "")
        if not doc_id:
            continue
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        docs[doc_id] = hit
    for rank, hit in enumerate(sem_hits):
        doc_id = str(hit.get("doc_id") or "")
        if not doc_id:
            continue
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        # Prefer denser payload if already seen; keep answer from either
        if doc_id not in docs:
            docs[doc_id] = hit
        else:
            # keep higher method score on the stored row for confidence display
            if float(hit.get("score") or 0) > float(docs[doc_id].get("score") or 0):
                merged = dict(docs[doc_id])
                merged["score"] = hit["score"]
                merged["method"] = "hybrid"
                docs[doc_id] = merged
    if not scores:
        return None
    best_id = max(scores, key=scores.get)
    best = dict(docs[best_id])
    best["rrf"] = scores[best_id]
    return best


def _ok_payload(
    *,
    query: str,
    best: dict[str, Any],
    path: str,
    lex_conf: float,
    sem_conf: float,
    overall: float,
    latency_ms: float,
    lex_ms: float = 0.0,
    sem_ms: float = 0.0,
    rerank_ms: float = 0.0,
) -> dict[str, Any]:
    return {
        "status": "ok",
        "query": query,
        "answer": best.get("answer") or "",
        "doc_id": best.get("doc_id") or "",
        "base_id": best.get("base_id") or "",
        "lang": best.get("lang") or "",
        "lang_selected": best.get("lang_selected") or "",
        "confidence": round(float(best.get("score") or overall), 4),
        "source": best.get("method") or path,
        "retrieval_path": path,
        "faq_path": path,
        "faq_lex_score": round(lex_conf, 4),
        "faq_sem_score": round(sem_conf, 4),
        "faq_overall": round(overall, 4),
        "faq_failure_class": "",
        "score_threshold": faq_gate_high(),
        "gate_high": faq_gate_high(),
        "gate_low": faq_gate_low(),
        "latency_ms": latency_ms,
        "latency_lex_ms": round(lex_ms, 2),
        "latency_sem_ms": round(sem_ms, 2),
        "latency_rerank_ms": round(rerank_ms, 2),
    }


def _miss_payload(
    *,
    query: str,
    path: str,
    lex_conf: float,
    sem_conf: float,
    overall: float,
    failure_class: str,
    latency_ms: float,
    lex_ms: float = 0.0,
    sem_ms: float = 0.0,
    rerank_ms: float = 0.0,
) -> dict[str, Any]:
    return {
        "status": "miss",
        "query": query,
        "answer": "",
        "doc_id": "",
        "confidence": round(overall, 4),
        "source": "",
        "retrieval_path": path,
        "faq_path": path,
        "faq_lex_score": round(lex_conf, 4),
        "faq_sem_score": round(sem_conf, 4),
        "faq_overall": round(overall, 4),
        "faq_failure_class": failure_class,
        "score_threshold": faq_gate_high(),
        "gate_high": faq_gate_high(),
        "gate_low": faq_gate_low(),
        "latency_ms": latency_ms,
        "latency_lex_ms": round(lex_ms, 2),
        "latency_sem_ms": round(sem_ms, 2),
        "latency_rerank_ms": round(rerank_ms, 2),
        # No near-miss hits in tool payload (grounding).
        "hits": [],
    }


def search_faq(
    query: str,
    *,
    top_k: int = 10,
    preferred_lang: str | None = None,
) -> dict[str, Any]:
    """Hybrid FAQ search. Never returns status='stub'. Miss payloads omit weak hits.

    ``preferred_lang`` must come from LanguageManager (via ToolStats), not a
    second detector. When set to hi/en, prefer that policy pack / sibling answer.
    """
    started = time.perf_counter()
    query = (query or "").strip()
    if not query:
        return _miss_payload(
            query=query,
            path="miss",
            lex_conf=0.0,
            sem_conf=0.0,
            overall=0.0,
            failure_class="coverage",
            latency_ms=0.0,
        )

    require_qdrant()
    _ensure_bm25()
    high = faq_gate_high()
    low = faq_gate_low()
    if low > high:
        low = high
    pref = _normalize_preferred_lang(preferred_lang)

    # Embed once — reused by cache + dense.
    query_vec = embed_texts([query])[0]

    cached = _cache_lookup(query, query_vec)
    if cached is not None:
        cached["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        if pref and cached.get("status") == "ok":
            best = {
                "doc_id": cached.get("doc_id") or "",
                "base_id": cached.get("base_id")
                or str(cached.get("doc_id") or "").rsplit("__", 1)[0],
                "lang": cached.get("lang") or "",
                "title": cached.get("title") or "",
                "question": cached.get("question") or "",
                "answer": cached.get("answer") or "",
                "score": cached.get("confidence") or 0.0,
            }
            preferred = _prefer_lang_best(best, preferred_lang=pref, candidates=[best])
            if preferred:
                cached["answer"] = preferred.get("answer") or cached.get("answer")
                cached["doc_id"] = preferred.get("doc_id") or cached.get("doc_id")
                cached["base_id"] = preferred.get("base_id") or ""
                cached["lang"] = preferred.get("lang") or ""
                cached["lang_selected"] = preferred.get("lang_selected") or "cache"
        logger.info(
            "memory_faq_search path=cache status=ok conf={} lang={} latency_ms={}",
            cached.get("confidence"),
            cached.get("lang"),
            cached.get("latency_ms"),
        )
        return cached

    stage_k = max(top_k, faq_rerank_cap())

    def _lex() -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        hits = _bm25_search(query, top_k=stage_k)
        return hits, (time.perf_counter() - t0) * 1000

    def _sem() -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        hits = _dense_search(query_vec, top_k=stage_k)
        return hits, (time.perf_counter() - t0) * 1000

    fut_lex = _pool.submit(_lex)
    fut_sem = _pool.submit(_sem)
    lex_hits, lex_ms = fut_lex.result()
    sem_hits, sem_ms = fut_sem.result()
    all_candidates = lex_hits + sem_hits

    lex_conf = float(lex_hits[0]["score"]) if lex_hits else 0.0
    sem_conf = float(sem_hits[0]["score"]) if sem_hits else 0.0
    overall = max(lex_conf, sem_conf)

    if not _bm25_docs:
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return _miss_payload(
            query=query,
            path="miss",
            lex_conf=lex_conf,
            sem_conf=sem_conf,
            overall=overall,
            failure_class="coverage",
            latency_ms=latency_ms,
            lex_ms=lex_ms,
            sem_ms=sem_ms,
        )

    def _finalize_ok(best: dict[str, Any], *, path: str, **payload_kw: Any) -> dict[str, Any]:
        preferred = _prefer_lang_best(
            best, preferred_lang=pref, candidates=all_candidates
        ) or best
        result = _ok_payload(query=query, best=preferred, path=path, **payload_kw)
        _cache_store(
            query,
            query_vec,
            answer=result["answer"],
            doc_id=str(result["doc_id"]),
            base_id=str(result.get("base_id") or ""),
            lang=str(result.get("lang") or ""),
        )
        return result

    # High confidence — accept via RRF over first-stage lists.
    # Lex floor blocks "nearest scheme" semantic-only false positives.
    if passes_high_accept(lex_conf, sem_conf):
        best = _rrf_pick(lex_hits, sem_hits)
        if best is None:
            if lex_conf >= sem_conf and lex_hits:
                best = lex_hits[0]
            else:
                best = sem_hits[0] if sem_hits else lex_hits[0]
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        result = _finalize_ok(
            best,
            path="first_stage",
            lex_conf=lex_conf,
            sem_conf=sem_conf,
            overall=overall,
            latency_ms=latency_ms,
            lex_ms=lex_ms,
            sem_ms=sem_ms,
        )
        logger.info(
            "memory_faq_search path=first_stage status=ok lex={:.3f} sem={:.3f} "
            "overall={:.3f} doc_id={} lang={} lex_ms={:.0f} sem_ms={:.0f} latency_ms={}",
            lex_conf,
            sem_conf,
            overall,
            result.get("doc_id"),
            result.get("lang"),
            lex_ms,
            sem_ms,
            latency_ms,
        )
        return result

    # Hard miss before re-rank.
    if overall < low:
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        result = _miss_payload(
            query=query,
            path="miss",
            lex_conf=lex_conf,
            sem_conf=sem_conf,
            overall=overall,
            failure_class="retrieval",
            latency_ms=latency_ms,
            lex_ms=lex_ms,
            sem_ms=sem_ms,
        )
        logger.info(
            "memory_faq_search path=miss status=miss lex={:.3f} sem={:.3f} overall={:.3f} "
            "failure=retrieval latency_ms={}",
            lex_conf,
            sem_conf,
            overall,
            latency_ms,
        )
        return result

    # Gray zone — merge/dedupe + cross-encoder re-rank.
    cap = faq_rerank_cap()
    candidates = _merge_candidates(lex_hits, sem_hits, cap=cap)
    all_candidates = candidates + all_candidates
    t_rr = time.perf_counter()
    ranked = _rerank(query, candidates)
    rerank_ms = (time.perf_counter() - t_rr) * 1000
    best = ranked[0] if ranked else None
    rr_score = float(best.get("score") or 0.0) if best else 0.0
    latency_ms = round((time.perf_counter() - started) * 1000, 2)

    if best and rr_score >= high and best.get("answer"):
        result = _finalize_ok(
            best,
            path="rerank",
            lex_conf=lex_conf,
            sem_conf=sem_conf,
            overall=max(overall, rr_score),
            latency_ms=latency_ms,
            lex_ms=lex_ms,
            sem_ms=sem_ms,
            rerank_ms=rerank_ms,
        )
        result["faq_overall"] = round(rr_score, 4)
        result["confidence"] = round(rr_score, 4)
        logger.info(
            "memory_faq_search path=rerank status=ok rr={:.3f} lex={:.3f} sem={:.3f} "
            "lang={} rerank_ms={:.0f} latency_ms={}",
            rr_score,
            lex_conf,
            sem_conf,
            result.get("lang"),
            rerank_ms,
            latency_ms,
        )
        return result

    result = _miss_payload(
        query=query,
        path="miss",
        lex_conf=lex_conf,
        sem_conf=sem_conf,
        overall=max(overall, rr_score),
        failure_class="retrieval",
        latency_ms=latency_ms,
        lex_ms=lex_ms,
        sem_ms=sem_ms,
        rerank_ms=rerank_ms,
    )
    logger.info(
        "memory_faq_search path=miss status=miss after_rerank rr={:.3f} failure=retrieval "
        "latency_ms={}",
        rr_score,
        latency_ms,
    )
    return result
