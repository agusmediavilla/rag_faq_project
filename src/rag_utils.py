import json
import math
import os
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_FAQ_PATH = BASE_DIR / "data" / "faq_document.txt"
DEFAULT_INDEX_PATH = BASE_DIR / "outputs" / "index.json"
DEFAULT_PROMPTS_DIR = BASE_DIR / "prompts"


def load_env(env_path: Path | None = None) -> None:
    """Carga variables desde .env sin dependencias externas."""
    env_file = env_path or BASE_DIR / ".env"
    if not env_file.exists():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def read_text_file(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_into_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def split_into_chunks(text: str, chunk_size: int = 80, overlap: int = 20) -> List[Dict]:
    """Chunking por oraciones con solapamiento por palabras.

    Evita chunks mínimos inútiles y preserva mejor el contexto semántico.
    """
    if chunk_size <= overlap:
        raise ValueError("chunk_size debe ser mayor que overlap")

    clean_text = normalize_whitespace(text)
    paragraphs = [p.strip() for p in clean_text.split("\n\n") if p.strip()]

    sentences: List[str] = []
    for paragraph in paragraphs:
        paragraph_sentences = _split_into_sentences(paragraph)
        if paragraph_sentences:
            sentences.extend(paragraph_sentences)
        else:
            sentences.append(paragraph)

    chunks: List[Dict] = []
    current_words: List[str] = []
    chunk_id = 1

    def flush_chunk(words: List[str]) -> List[str]:
        nonlocal chunk_id
        if not words:
            return []
        text_value = " ".join(words).strip()
        if not text_value:
            return []
        chunks.append({
            "chunk_id": chunk_id,
            "text": text_value,
            "word_count": len(words),
        })
        chunk_id += 1
        return words[-overlap:] if overlap > 0 else []

    for sentence in sentences:
        sent_words = sentence.split()
        if not sent_words:
            continue

        # Si la oración sola supera el tamaño, se parte internamente.
        if len(sent_words) > chunk_size:
            if current_words:
                current_words = flush_chunk(current_words)
            start = 0
            while start < len(sent_words):
                end = min(start + chunk_size, len(sent_words))
                piece = sent_words[start:end]
                if len(piece) < 30 and chunks:
                    # unir piezas demasiado cortas al chunk anterior cuando sea posible
                    prev = chunks[-1]
                    prev_words = prev["text"].split()
                    merged = prev_words + piece
                    prev["text"] = " ".join(merged)
                    prev["word_count"] = len(merged)
                else:
                    chunks.append({
                        "chunk_id": chunk_id,
                        "text": " ".join(piece).strip(),
                        "word_count": len(piece),
                    })
                    chunk_id += 1
                start += max(1, chunk_size - overlap)
            current_words = []
            continue

        if len(current_words) + len(sent_words) <= chunk_size:
            current_words.extend(sent_words)
            continue

        current_words = flush_chunk(current_words)
        current_words.extend(sent_words)

    if current_words:
        flush_chunk(current_words)

    # Merge final tiny chunk if needed
    if len(chunks) >= 2 and chunks[-1]["word_count"] < 40:
        prev = chunks[-2]
        merged_words = prev["text"].split() + chunks[-1]["text"].split()
        prev["text"] = " ".join(merged_words)
        prev["word_count"] = len(merged_words)
        chunks.pop()

    # Reindex to keep ids contiguous
    for idx, item in enumerate(chunks, start=1):
        item["chunk_id"] = idx

    return chunks


def _tokenize_for_local_embedding(text: str) -> List[str]:
    return re.findall(r"[a-záéíóúñü0-9]+", text.lower())


def _simple_stem(token: str) -> str:
    token = token.lower()
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > 4 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def _expand_query_tokens(tokens: List[str]) -> List[str]:
    synonyms = {
        "forgot": ["forget", "reset", "password", "login"],
        "forget": ["forgot", "reset", "password", "login"],
        "password": ["reset", "forgot", "login", "credentials"],
        "reset": ["password", "forgot", "email", "link"],
        "login": ["password", "account", "access", "signin", "sign", "lock"],
        "employee": ["user", "account", "worker"],
        "account": ["access", "login", "user"],
    }
    expanded = list(tokens)
    for token in tokens:
        expanded.extend(synonyms.get(token, []))
        stem = _simple_stem(token)
        if stem != token:
            expanded.append(stem)
    return expanded


def local_embedding(text: str, dimensions: int = 384) -> List[float]:
    """Embedding local liviano basado en hashing estable."""
    vector = [0.0] * dimensions
    tokens = _tokenize_for_local_embedding(text)
    expanded_tokens = _expand_query_tokens(tokens)
    for token in expanded_tokens:
        stable_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(token))
        idx = stable_hash % dimensions
        vector[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def call_openai_embeddings(texts: List[str], model: str) -> List[List[float]]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY no está configurada")

    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    request = urllib.request.Request(
        url="https://api.openai.com/v1/embeddings",
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode("utf-8"))
    ordered = sorted(body["data"], key=lambda item: item["index"])
    return [item["embedding"] for item in ordered]


def generate_embeddings(texts: List[str], model: str) -> Tuple[List[List[float]], str]:
    use_openai = os.getenv("USE_OPENAI", "false").lower() == "true"
    if use_openai and os.getenv("OPENAI_API_KEY"):
        try:
            return call_openai_embeddings(texts, model), "openai"
        except Exception:
            pass
    return [local_embedding(text) for text in texts], "local_hashing_v2"


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a)) or 1.0
    norm_b = math.sqrt(sum(b * b for b in vec_b)) or 1.0
    return dot / (norm_a * norm_b)


def lexical_overlap_score(query: str, text: str) -> float:
    q_tokens = _expand_query_tokens(_tokenize_for_local_embedding(query))
    t_tokens = set(_tokenize_for_local_embedding(text))
    if not q_tokens:
        return 0.0
    matches = sum(1 for tok in q_tokens if tok in t_tokens or _simple_stem(tok) in t_tokens)
    return matches / len(q_tokens)


def phrase_boost_score(query: str, text: str) -> float:
    q = query.lower()
    t = text.lower()
    boosts = 0.0
    phrases = [
        ("forgot password", 1.2),
        ("reset password", 1.1),
        ("password reset", 1.1),
        ("login page", 0.7),
        ("reset email", 0.6),
        ("employee account", 0.4),
    ]
    for phrase, value in phrases:
        if phrase in q and phrase in t:
            boosts += value
    if "password" in q and "password" in t:
        boosts += 0.5
    if "reset" in q and "reset" in t:
        boosts += 0.4
    if "forgot" in q and "forgot" in t:
        boosts += 0.4
    return boosts


def hybrid_search(question: str, index_items: List[Dict], top_k: int = 3) -> List[Dict]:
    query_vector, _ = generate_embeddings([question], os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    query_vector = query_vector[0]

    scored = []
    for item in index_items:
        vector_score = cosine_similarity(query_vector, item["embedding"])
        lexical_score = lexical_overlap_score(question, item["text"])
        boost_score = phrase_boost_score(question, item["text"])
        final_score = 0.55 * vector_score + 0.30 * lexical_score + 0.15 * min(boost_score, 1.5)
        scored.append({
            "chunk_id": item["chunk_id"],
            "text": item["text"],
            "word_count": item["word_count"],
            "vector_score": round(vector_score, 6),
            "lexical_score": round(lexical_score, 6),
            "boost_score": round(boost_score, 6),
            "final_score": round(final_score, 6),
        })

    scored.sort(key=lambda x: x["final_score"], reverse=True)
    return scored[:top_k]


def load_prompt(prompt_name: str) -> str:
    return (DEFAULT_PROMPTS_DIR / prompt_name).read_text(encoding="utf-8").strip()


def build_context(chunks: List[Dict]) -> str:
    return "\n\n".join(f"[Chunk {c['chunk_id']}]\n{c['text']}" for c in chunks)


def call_openai_chat(system_prompt: str, user_prompt: str, model: str) -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY no está configurada")

    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
    }).encode("utf-8")

    request = urllib.request.Request(
        url="https://api.openai.com/v1/chat/completions",
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"].strip()


def heuristic_answer(question: str, chunks: List[Dict]) -> str:
    q = question.lower()
    all_sentences: List[str] = []
    for chunk in chunks:
        all_sentences.extend(_split_into_sentences(chunk["text"]))

    def sentence_score(sentence: str) -> float:
        score = lexical_overlap_score(q, sentence) + phrase_boost_score(q, sentence)
        if "forgot password" in q and "forgot password" in sentence.lower():
            score += 2.0
        if "reset" in q and "reset" in sentence.lower():
            score += 1.2
        if "password" in q and "password" in sentence.lower():
            score += 1.0
        if "email" in sentence.lower() and ("password" in q or "reset" in q):
            score += 0.3
        return score

    ranked = sorted(all_sentences, key=sentence_score, reverse=True)
    selected: List[str] = []
    seen = set()
    for sentence in ranked:
        normalized = sentence.strip().lower()
        if not normalized or normalized in seen:
            continue
        if sentence_score(sentence) <= 0:
            continue
        selected.append(sentence.strip())
        seen.add(normalized)
        if len(selected) == 3:
            break

    if not selected:
        return (
            "No hay suficiente información en los fragmentos recuperados para responder con seguridad. "
            "Conviene revisar documentación adicional o escalar el caso."
        )

    answer = " ".join(selected)
    return re.sub(r"\s+", " ", answer).strip()


def generate_answer(question: str, chunks: List[Dict]) -> Tuple[str, str]:
    use_openai = os.getenv("USE_OPENAI", "false").lower() == "true"
    if use_openai and os.getenv("OPENAI_API_KEY"):
        try:
            system_prompt = load_prompt("rag_system_prompt.txt")
            user_prompt = load_prompt("rag_user_prompt.txt").format(
                user_question=question,
                retrieved_context=build_context(chunks),
            )
            return call_openai_chat(system_prompt, user_prompt, os.getenv("CHAT_MODEL", "gpt-4.1-mini")), "openai"
        except Exception:
            pass
    return heuristic_answer(question, chunks), "heuristic"


def evaluate_response(user_question: str, system_answer: str, chunks_related: List[Dict]) -> Dict:
    question_tokens = set(_tokenize_for_local_embedding(user_question))
    answer_tokens = set(_tokenize_for_local_embedding(system_answer))
    chunk_text = " ".join(chunk["text"] for chunk in chunks_related)
    chunk_tokens = set(_tokenize_for_local_embedding(chunk_text))

    relevance = len(question_tokens & chunk_tokens) / max(len(question_tokens), 1)
    fidelity = len(answer_tokens & chunk_tokens) / max(len(answer_tokens), 1)
    completeness = min(1.0, len(system_answer.split()) / 40)

    score = round((0.4 * relevance + 0.4 * fidelity + 0.2 * completeness) * 10)
    score = max(0, min(10, score))
    reason = (
        f"Puntaje {score}: la relevancia estimada de los chunks fue {relevance:.2f}, "
        f"la fidelidad de la respuesta respecto del contexto fue {fidelity:.2f} "
        f"y la completitud aproximada fue {completeness:.2f}."
    )
    return {"score": score, "reason": reason}


def save_json(data: Dict | List, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> Dict | List:
    return json.loads(Path(path).read_text(encoding="utf-8"))
