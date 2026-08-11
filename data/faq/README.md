# FAQ policy packs

Simulate separate English and Hindi policy document versions:

| File | Role |
|---|---|
| [`schemes.en.json`](schemes.en.json) | English policy pack |
| [`schemes.hi.json`](schemes.hi.json) | Hindi (Devanagari) policy pack |

Each row has `base_id` + `lang` (`en`|`hi`). Runtime id is `{base_id}__{lang}`.

`LanguageManager.current_language` selects which pack’s answer to speak when both exist.

**Lexical BM25 preprocess:** Latin → NLTK English stopwords + Snowball; Devanagari → `indic-nlp-library` tokenize + [`hindi_stopwords.txt`](hindi_stopwords.txt). Scoring remains `rank_bm25`. Restart bot after changing the stop list (in-memory BM25 rebuild; no Qdrant `MEMORY_FAQ_REBUILD`).

**Retired:** monolingual `schemes.json` — do not seed from it.
