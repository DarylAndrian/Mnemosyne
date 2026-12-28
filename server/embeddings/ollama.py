"""Embedding client for Ollama (nomic-embed-text)."""

from __future__ import annotations

import httpx

from ..config import Settings


class OllamaEmbedder:
    """Generates 768-dim embeddings via the local Ollama API."""

    def __init__(self, settings: Settings):
        self._url = settings.ollama_url.rstrip("/")
        self._model = settings.embed_model
        self._client = httpx.AsyncClient(timeout=60.0)

    async def embed(self, text: str) -> list[float]:
        resp = await self._client.post(
            f"{self._url}/api/embed",
            # keep_alive must be set on EVERY Ollama endpoint we touch, not just
            # /api/generate. The extraction pipeline alternates embed (this
            # model) with generate (the 17 GB chat model); an embed without
            # keep_alive lets Ollama treat the resident chat model as evictable,
            # and each eviction costs a ~180s cold reload that exceeds the
            # extract timeout. Measured 2026-12-08: warm generate 32s vs
            # post-embed generate 180s with load 179s.
            #
            # "30m" NOT -1: Daryl 2026-12-28 - the box sits idle most of the
            # time and pinning the 16 GB model forever left RAM at 95%. 30 min
            # of grace keeps back-to-back extraction warm while letting the
            # machine breathe between batches. Measured: pinned = 1.4 GB free,
            # idle = 23.4 GB free.
            json={"model": self._model, "input": text, "keep_alive": "30m"},
        )
        resp.raise_for_status()
        data = resp.json()
        vectors = data.get("embeddings") or []
        if not vectors:
            raise RuntimeError(f"Ollama returned no embedding: {data}")
        return vectors[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        resp = await self._client.post(
            f"{self._url}/api/embed",
            json={"model": self._model, "input": texts, "keep_alive": "30m"},
        )
        resp.raise_for_status()
        return resp.json().get("embeddings") or []

    async def health(self) -> bool:
        try:
            resp = await self._client.get(f"{self._url}/api/tags", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def has_model(self, name: str) -> bool:
        """True when `name` is present in Ollama's model list.

        Cheap: a tags listing only, no weights loaded (a real generate would
        pull 16 GB into RAM on every health probe). This is what turns "every
        extraction 404s and nobody knows why" into a visible 503.

        Returns True on any doubt so a transient Ollama hiccup cannot itself
        flip health to unhealthy -- `health()` already reports Ollama being
        down, and that must stay the single source for it.
        """
        if not name:
            return True
        try:
            resp = await self._client.get(f"{self._url}/api/tags", timeout=5.0)
            if resp.status_code != 200:
                return True
            names = [m.get("name", "") for m in resp.json().get("models", [])]
            return name in names or f"{name}:latest" in names
        except Exception:
            return True

    async def close(self) -> None:
        await self._client.aclose()
