"""Chroma vector memory with separate Live (Gemini) and Demo (local fallback) collections."""

import hashlib
import math
import os
import re
from typing import Any

import config

try:
    import chromadb
    from chromadb import EmbeddingFunction, Documents, Embeddings

    CHROMA_AVAILABLE = True
except Exception:
    chromadb = None  # type: ignore
    EmbeddingFunction = object  # type: ignore
    Documents = list  # type: ignore
    Embeddings = list  # type: ignore
    CHROMA_AVAILABLE = False

_DEMO_DIM = 64
_CLIENT: Any = None


class LocalHashEmbeddingFunction(EmbeddingFunction):
    """Tiny dependency-free local embedding fallback for Demo mode.

    Avoids downloading an 80+ MB ONNX model on Streamlit Community Cloud cold starts.
    """

    def __init__(self):
        pass

    @staticmethod
    def name() -> str:
        return "local_hash_demo"

    def get_config(self) -> dict[str, Any]:
        return {"dim": _DEMO_DIM}

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002
        vectors: list[list[float]] = []
        for text in input:
            vec = [0.0] * _DEMO_DIM
            tokens = re.findall(r"[a-z0-9]+", str(text).lower())
            if not tokens:
                vectors.append(vec)
                continue
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "big") % _DEMO_DIM
                sign = 1.0 if digest[2] % 2 == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class GeminiEmbeddingFunction(EmbeddingFunction):
    """Uses Gemini embeddings via google-genai when running in Live mode."""

    def __init__(self, api_key: str, model_name: str = config.GEMINI_EMBEDDING_MODEL):
        self._api_key = api_key
        self._model_name = model_name

    @staticmethod
    def name() -> str:
        return "gemini_live_embeddings"

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self._model_name}

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002
        from google import genai

        client = genai.Client(api_key=self._api_key)
        response = client.models.embed_content(
            model=self._model_name,
            contents=list(input),
        )
        return [list(emb.values) for emb in response.embeddings]


def _get_client():
    global _CLIENT
    if not CHROMA_AVAILABLE:
        return None
    if _CLIENT is None:
        _CLIENT = chromadb.Client()
    return _CLIENT


def _frame_to_text(frame: dict) -> str:
    plate = f", plate {frame['plate']}" if frame.get("plate") else ""
    return (
        f"{frame.get('timestamp', '')} at {frame.get('location', '')} "
        f"(alt {frame.get('altitude_m', 0)}m): {frame.get('raw_text', '')} "
        f"[{frame.get('object_type', 'unknown')} {frame.get('object_id', '')}{plate}]"
    )


def get_collection_name(mode: str) -> str:
    return (
        config.CHROMA_COLLECTION_LIVE
        if mode == "live"
        else config.CHROMA_COLLECTION_DEMO
    )


def _get_collection(mode: str = "demo", api_key: str | None = None):
    """Return the Live or Demo Chroma collection (always kept separate)."""
    client = _get_client()
    if client is None:
        return None, "chromadb_unavailable"

    use_live = mode == "live" and bool(api_key or os.environ.get("GEMINI_API_KEY"))
    if use_live:
        key = api_key or os.environ.get("GEMINI_API_KEY", "")
        emb_fn = GeminiEmbeddingFunction(api_key=key)
        name = config.CHROMA_COLLECTION_LIVE
        actual_mode = "live"
    else:
        emb_fn = LocalHashEmbeddingFunction()
        name = config.CHROMA_COLLECTION_DEMO
        actual_mode = "demo"

    collection = client.get_or_create_collection(
        name=name,
        embedding_function=emb_fn,
    )
    return collection, actual_mode


def rebuild_memory(
    frames: list[dict],
    mode: str = "demo",
    api_key: str | None = None,
) -> dict:
    """Clear and rebuild the selected Chroma collection from stored SQLite frames."""
    client = _get_client()
    if client is None:
        return {"ok": False, "collection": None, "mode": "demo", "count": 0, "error": "chromadb unavailable"}

    target_mode = "live" if (mode == "live" and api_key) else "demo"
    col_name = get_collection_name(target_mode)
    try:
        try:
            client.delete_collection(name=col_name)
        except Exception:
            pass

        collection, actual_mode = _get_collection(mode=target_mode, api_key=api_key)
        if collection is None:
            return {"ok": False, "collection": None, "mode": "demo", "count": 0, "error": "collection unavailable"}

        if frames:
            collection.add(
                ids=[f"frame_{f['id']}" for f in frames],
                documents=[_frame_to_text(f) for f in frames],
                metadatas=[
                    {
                        "frame_id": int(f["id"]),
                        "scenario": str(f.get("scenario", "")),
                        "timestamp": str(f.get("timestamp", "")),
                        "location": str(f.get("location", "")),
                        "object_type": str(f.get("object_type", "")),
                    }
                    for f in frames
                ],
            )
        return {
            "ok": True,
            "collection": col_name,
            "mode": actual_mode,
            "count": len(frames),
            "error": None,
        }
    except Exception as exc:
        # Fallback cleanly to the separate Demo collection if live embeddings fail
        if target_mode == "live":
            res = rebuild_memory(frames, mode="demo", api_key=None)
            res["error"] = f"Live embedding failed, fell back to demo collection: {exc}"
            return res
        return {"ok": False, "collection": col_name, "mode": "demo", "count": 0, "error": str(exc)}


def index_frame(
    frame: dict,
    mode: str = "demo",
    api_key: str | None = None,
) -> dict:
    """Add or update a single frame in the appropriate Chroma collection."""
    target_mode = "live" if (mode == "live" and api_key) else "demo"
    try:
        collection, actual_mode = _get_collection(mode=target_mode, api_key=api_key)
        if collection is None:
            return {"ok": False, "mode": "demo", "error": "chromadb unavailable"}

        fid = f"frame_{frame['id']}"
        collection.upsert(
            ids=[fid],
            documents=[_frame_to_text(frame)],
            metadatas=[
                {
                    "frame_id": int(frame["id"]),
                    "scenario": str(frame.get("scenario", "")),
                    "timestamp": str(frame.get("timestamp", "")),
                    "location": str(frame.get("location", "")),
                    "object_type": str(frame.get("object_type", "")),
                }
            ],
        )
        return {"ok": True, "mode": actual_mode, "collection": get_collection_name(actual_mode), "error": None}
    except Exception as exc:
        if target_mode == "live":
            res = index_frame(frame, mode="demo", api_key=None)
            res["error"] = f"Live embedding failed, used demo collection: {exc}"
            return res
        return {"ok": False, "mode": "demo", "error": str(exc)}


def search_memory(
    query: str,
    scenario: str | None = None,
    n_results: int = 5,
    mode: str = "demo",
    api_key: str | None = None,
) -> list[dict]:
    """Semantic search over the active Chroma collection."""
    if not query or not query.strip():
        return []
    target_mode = "live" if (mode == "live" and api_key) else "demo"
    try:
        collection, _ = _get_collection(mode=target_mode, api_key=api_key)
        if collection is None or collection.count() == 0:
            return []

        where = {"scenario": scenario} if scenario else None
        count = min(n_results, collection.count())
        results = collection.query(
            query_texts=[query.strip()],
            n_results=count,
            where=where,
        )
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]
        hits = []
        for doc, meta, dist in zip(docs, metas, dists):
            hits.append(
                {
                    "document": doc,
                    "metadata": meta,
                    "distance": round(float(dist), 4),
                }
            )
        return hits
    except Exception:
        if target_mode == "live":
            return search_memory(query, scenario=scenario, n_results=n_results, mode="demo", api_key=None)
        return []
