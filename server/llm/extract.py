"""Entity / relationship / fact extraction via local Ollama LLM.

Tuned for a local CPU-only model: tight JSON-only prompt, validation, and
retry-on-parse-failure (max 2 retries).
"""

from __future__ import annotations

import json
import logging
import re

import httpx

from ..config import Settings
from ..models import ExtractionResult

log = logging.getLogger("mnemosyne.extract")

EXTRACTION_PROMPT = """You are a precise information extraction system. Analyze the conversation and extract structured information.

Return ONLY a single valid JSON object with this exact shape:
{{
  "entities": [
    {{"name": "...", "type": "...", "description": "...", "aliases": []}}
  ],
  "relationships": [
    {{"from_name": "...", "to_name": "...", "type": "...", "properties": {{}}}}
  ],
  "facts": [
    {{"subject_name": "...", "content": "...", "confidence": 0.9}}
  ]
}}

Field rules:
- entities.type must be one of: Person, Project, Product, Board, Identifier, Service, API, Tool, Decision, Concept, Task
- Extract ONLY names that appear verbatim in the conversation. Never invent a person, product, board, or project.
- Do not extract generic words (user, agent, system, memory, task, note, conversation).
- Do NOT extract labels, headings or test scaffolding as entities: strings like "TEST NOTE", "TEST FACT", "SMOKE", "TEMPORARY", or a bare codeword value are framing, not things.
- Prefer specific products, boards, projects, people, and explicit ids over broad topics.

Relationships: from_name is the SUBJECT and to_name is the OBJECT, so the triple reads as a
plain sentence "SUBJECT VERB OBJECT". Use ACTIVE verb types only:
  OWNS, MANAGES, USES, WORKS_AT, LOCATED_IN, CREATED, DEPENDS_ON, PART_OF,
  HAS_PROPERTY, HAS_BEHAVIOR, DECIDED_ON, WORKING_ON, INTEGRATES_WITH, RELATED_TO
Never use passive labels (OWNED_BY, MANAGED_BY, CREATED_BY). If the sentence is passive,
flip the direction instead of changing the label.

Examples (literal braces are doubled below only because this template is .format()ed):
- "Kenny and Timothy own HOKI Reward"
    -> {{"from_name":"Kenny","to_name":"HOKI Reward","type":"OWNS"}}
    -> {{"from_name":"Timothy","to_name":"HOKI Reward","type":"OWNS"}}
- "Gusta is the PIC for Travel SIM"
    -> {{"from_name":"Gusta","to_name":"Travel SIM","type":"MANAGES"}}
- "Kenny works at HOKI"
    -> {{"from_name":"Kenny","to_name":"HOKI","type":"WORKS_AT"}}
- "the warehouse is located in Sendai"
    -> {{"from_name":"the warehouse","to_name":"Sendai","type":"LOCATED_IN"}}
- "Daryl deploys to the tunnel"
    -> {{"from_name":"Daryl","to_name":"the tunnel","type":"USES"}}
- Read-back check: "Kenny OWNS HOKI Reward" is a sentence; "Kenny OWNED_BY HOKI Reward" is not.

- facts.confidence: explicit statement = 0.95, clear inference = 0.8, guess = 0.6
- Emit a fact for EVERY substantive statement in the conversation, including
  ones you also turned into a relationship. A relationship between two named
  things is not a substitute for the fact that was said: "Gusta works at
  Travel SIM" must appear BOTH as the WORKS_AT relationship AND as a fact
  about Gusta. Facts are what recall quotes back, so anything left only as an
  edge is lost to a reader.
- Output ONLY the JSON object. No markdown fences, no commentary, no trailing text.
- Do not invent entities not mentioned in the conversation.
- Use consistent names (the most common form used in the conversation).
- Include aliases when alternative names appear.
- If there is nothing to extract, return {{"entities": [], "relationships": [], "facts": []}}.

Conversation:
{content}

Context: Agent={agent_id}, Session={session_id}, Tags={tags}
"""

ALLOWED_ENTITY_TYPES = {
    "Person", "Project", "Product", "Board", "Identifier", "Service", "API",
    "Tool", "Decision", "Concept", "Task", "Topic",
}

ALLOWED_REL_TYPES = {
    # Active verbs: the prompt asks for these so a triple reads as a sentence.
    "OWNS", "MANAGES", "USES", "WORKS_AT", "LOCATED_IN", "CREATED",
    "DEPENDS_ON", "PART_OF", "INTEGRATES_WITH", "HAS_PROPERTY", "HAS_BEHAVIOR",
    "DECIDED_ON", "WORKING_ON", "CONTRADICTS", "SUPERSEDES", "MENTIONED_IN",
    "RELATED_TO",
    # Legacy passive labels kept so pre-migration output still parses instead
    # of silently degrading to RELATED_TO. The prompt forbids these.
    "OWNED_BY", "MANAGED_BY", "CREATED_BY",
}


class ExtractionLLM:
    def __init__(self, settings: Settings):
        self._url = settings.ollama_url.rstrip("/")
        self._model = settings.extract_model
        # Extraction prompts can run 5-20s on CPU with 3b models
        # 600s, not 180s: on this CPU-only host a cold load of the 17 GB chat
        # model measures 157-180s on its own, so a 180s timeout could never be
        # satisfied by a cold call - every such episode died with ReadTimeout
        # and the queue looked broken when it was merely reloading weights.
        # Must stay ABOVE engine.EXTRACT_TIMEOUT_SECONDS (210 -> 620) or the
        # engine gives up first and the raise here is never observed.
        self._client = httpx.AsyncClient(timeout=600.0)

    async def extract(
        self,
        content: str,
        agent_id: str,
        session_id: str = "",
        tags: list[str] | None = None,
    ) -> ExtractionResult:
        prompt = EXTRACTION_PROMPT.format(
            content=content[:8000],  # cap input size for CPU inference
            agent_id=agent_id,
            session_id=session_id or "n/a",
            tags=", ".join(tags or []) or "none",
        )

        last_error = "no attempts made"
        for attempt in range(3):  # initial + 2 retries
            raw = await self._generate(prompt)
            parsed = self._parse_json(raw)
            if parsed is not None:
                return self._normalize(parsed)
            last_error = f"attempt {attempt + 1}: unparseable JSON from model"
            log.warning("Extraction %s (%s chars)", last_error, len(raw or ""))
            # Nudge the model harder on retry
            prompt = (
                "IMPORTANT: respond with ONLY the JSON object, nothing else.\n\n"
                + prompt
            )

        log.error("Extraction failed after 3 attempts: %s", last_error)
        return ExtractionResult()  # graceful degradation: raw episode still stored

    async def _generate(self, prompt: str) -> str:
        resp = await self._client.post(
            f"{self._url}/api/generate",
            json={
                "model": self._model,
                "prompt": prompt,
                "stream": False,
                # Reasoning models (Gemma 4, Qwen3, ...) burn their whole
                # output budget thinking before answering; with format="json"
                # that ran 144s per episode instead of 12s. Non-reasoning
                # models ignore this field (verified against both the old
                # qwen2.5:3b and the current Gemma 26B-A4B).
                "think": False,
                # Keep the model resident across the serial extraction queue.
                # Ollama's default keep_alive is 5 minutes, so a queue that
                # runs slower than one episode per 5 minutes unloads the model
                # between calls and every call pays a full cold load. Measured
                # on this box (CPU-only, 17 GB weights): load 157.2s of a
                # 157.8s request -- generation itself is 11-18 tok/s once warm.
                # The 180s read timeout below cannot absorb a reload PLUS a
                # real prompt, so every episode failed with ReadTimeout and the
                # queue looked like a backlog when it was an eviction loop.
                # "keep_alive" is accepted by /api/generate and ignored harmlessly
                # by servers that do not implement it.
                # Keep the model warm across the serial extraction queue, but do
                # NOT pin it forever. Daryl 2026-12-28: this box is used as a
                # server and sits idle most of the time; pinning the 16 GB model
                # permanently left RAM at 95% with nothing running. "30m" keeps
                # back-to-back queue items hot (they are ~2.7 min apart) while
                # letting the memory go when the batch finishes.
                # Measured: pinned -> 1.4 GB free, idle -> 23.4 GB free.
                # NOTE "-1" must be an integer if you ever want never-unload;
                # the string "-1" is rejected with HTTP 400.
                "keep_alive": "30m",
                # 4096, not 8192: the KV cache is allocated for the FULL
                # context even though the prompt is tiny. Measured across all
                # 395 episodes the largest content is 8,239 chars (~2,400
                # tokens) and the p95 is 1,327 chars, so 4096 comfortably
                # covers every case including the index. On this 32 GB host
                # the 17 GB weights plus an 8192-token KV cache tipped the box
                # into memory-pressure eviction - the model was unloaded and
                # reloaded mid-queue (~180s per reload).
                "options": {"temperature": 0.1, "num_ctx": 4096},
                "format": "json",
            },
        )
        resp.raise_for_status()
        return resp.json().get("response", "")

    @staticmethod
    def _parse_json(text: str) -> dict | None:
        """Robust JSON extraction: direct, fenced-block, and first-brace scan."""
        text = text.strip()
        if not text:
            return None
        # Direct parse
        try:
            data = json.loads(text)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            pass
        # Markdown fence
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(1))
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                pass
        # First { ... last } scan
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(text[start : end + 1])
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                pass
        return None

    @staticmethod
    def _normalize(data: dict) -> ExtractionResult:
        """Coerce model output into typed models, dropping invalid rows."""
        entities = []
        relationships = []
        facts = []
        try:
            for e in data.get("entities", []) or []:
                if not isinstance(e, dict) or not e.get("name"):
                    continue
                from ..models import EntityOut
                raw_type = str(e.get("type", "Concept")).strip()[:50] or "Concept"
                if raw_type not in ALLOWED_ENTITY_TYPES:
                    raw_type = "Concept"
                raw_aliases = e.get("aliases") or []
                if isinstance(raw_aliases, str):
                    raw_aliases = [raw_aliases]
                entities.append(EntityOut(
                    name=str(e["name"]).strip()[:200],
                    type=raw_type,
                    description=str(e.get("description", ""))[:1000],
                    aliases=[str(a).strip()[:200] for a in raw_aliases if str(a).strip()][:10],
                ))
            for r in data.get("relationships", []) or []:
                if not isinstance(r, dict):
                    continue
                f, t = str(r.get("from_name", "")).strip(), str(r.get("to_name", "")).strip()
                if not f or not t:
                    continue
                rel_type = str(r.get("type", "RELATED_TO")).strip().upper()
                if rel_type not in ALLOWED_REL_TYPES:
                    rel_type = "RELATED_TO"
                from ..models import RelationshipOut
                relationships.append(RelationshipOut(
                    from_name=f,
                    to_name=t,
                    type=rel_type,
                    properties=r.get("properties") if isinstance(r.get("properties"), dict) else {},
                ))
            for fct in data.get("facts", []) or []:
                if not isinstance(fct, dict) or not fct.get("content"):
                    continue
                try:
                    conf = float(fct.get("confidence", 0.8))
                except (TypeError, ValueError):
                    conf = 0.8
                from ..models import FactOut
                facts.append(FactOut(
                    subject_name=str(fct.get("subject_name", "")).strip()[:200],
                    content=str(fct["content"]).strip()[:2000],
                    confidence=max(0.0, min(1.0, conf)),
                ))
            return ExtractionResult(entities=entities, relationships=relationships, facts=facts)
        except Exception as exc:  # noqa: BLE001
            log.error("Normalization failed: %s", exc)
            return ExtractionResult()

    async def close(self) -> None:
        await self._client.aclose()
