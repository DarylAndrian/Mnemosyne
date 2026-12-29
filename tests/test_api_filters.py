"""HTTP API: /api/graph exclude_types and /api/entity edge endpoint types.

The graph here is a small in-memory stand-in that answers the handler's
queries and honours their parameters the way Neo4j would (filter, then LIMIT).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

import server.main as main
from server.config import Settings
from server.engine import MemoryEngine
from server.graph import queries as Q


class ApiGraph:
    """Answers the /api/graph and /api/entity queries from plain dicts."""

    def __init__(self, entities: dict[str, dict], edges: list[tuple[str, str, str]], episodes=(), mentions=()):
        self.entities = entities          # id -> {name, type}
        self.edges = edges                # (from_id, rel, to_id)
        self.episodes = list(episodes)    # episode ids
        self.mentions = list(mentions)    # (entity_id, episode_id)
        self.seen: list[tuple[str, dict]] = []

    async def ping(self) -> bool:
        return True

    def _type(self, eid: str) -> str:
        return self.entities[eid].get("type") or "Concept"

    async def run_one(self, query: str, **params):
        return None

    async def run(self, query: str, **params) -> list[dict]:
        self.seen.append((query, params))
        excl = set(params.get("exclude_types") or [])
        limit = params.get("limit", 10**9)
        if "RETURN e.id AS id, e.name AS name" in query and "MATCH (e:Entity" in query:
            rows = [
                {"id": k, "name": v.get("name"), "type": v.get("type"), "description": "",
                 "aliases": [], "ac": 0}
                for k, v in self.entities.items()
                if (params.get("t") is None or v.get("type") == params["t"])
                and self._type(k) not in excl
            ]
            return rows[:limit]
        if "MATCH (ep:Episode) WHERE" in query:
            return [{"id": e, "summary": e, "content": e, "tags": []} for e in self.episodes][:limit]
        if "a.id IN $ids AND b.id IN $ids" in query:
            ids = set(params["ids"])
            return [{"from_id": a, "to_id": b, "rel_type": r} for a, r, b in self.edges if a in ids and b in ids]
        if "MATCH (a:Entity)-[r]->(b:Entity)" in query and "WHERE a.id IN $ids" in query:
            ids = set(params["ids"])
            out = []
            for a, r, b in self.edges:
                if a in ids and b in self.entities and self._type(b) not in excl:
                    out.append({"from_id": a, "to_id": b, "rel_type": r, "to_name": self.entities[b].get("name"),
                                "to_type": self._type(b), "to_id2": b})
            return out[:limit]
        if "RETURN DISTINCT e.id AS id, e.name AS name" in query:
            eps = set(params["ep_ids"])
            seen, out = set(), []
            for eid, ep in self.mentions:
                if ep in eps and eid not in seen and self._type(eid) not in excl:
                    seen.add(eid)
                    out.append({"id": eid, "name": self.entities[eid].get("name"),
                                "type": self.entities[eid].get("type"), "description": "", "aliases": []})
            return out[:limit]
        if "RETURN e.id AS from_id, ep.id AS to_id" in query:
            eps = set(params["ep_ids"])
            return [{"from_id": eid, "to_id": ep, "target": ep} for eid, ep in self.mentions
                    if ep in eps and self._type(eid) not in excl][:limit]
        if "UNION ALL" in query:
            ids = set(params["ids"])
            rows = [{"id": e, "kind": "Entity", "type": self.entities[e].get("type")}
                    for e in self.entities if e in ids]
            rows += [{"id": e, "kind": "Episode", "type": None} for e in self.episodes if e in ids]
            return rows
        return []


class StubEngine:
    def __init__(self, graph, context_edges=None):
        self.graph = graph
        self._context_edges = context_edges or []

    async def context(self, name, depth_limit=100):
        return {"entity": name, "edges": [dict(e) for e in self._context_edges], "edge_count": len(self._context_edges)}


def _client(monkeypatch, engine) -> TestClient:
    import asyncio

    monkeypatch.setattr(main, "engine", engine)
    app = Starlette()
    asyncio.run(main._mount_api(app))
    return TestClient(app)


ENTITIES = {
    "a": {"name": "Alpha", "type": "Project"},
    "b": {"name": "Beta", "type": "Person"},
    "c": {"name": "Gamma", "type": None},          # missing type counts as Concept
    "d": {"name": "Delta", "type": "Person"},
}
EDGES = [("a", "USES", "b"), ("b", "RELATED_TO", "c"), ("a", "OWNED_BY", "d")]


def test_exclude_types_filters_nodes_before_limit(monkeypatch):
    graph = ApiGraph(ENTITIES, EDGES)
    client = _client(monkeypatch, StubEngine(graph))
    body = client.get("/api/graph?limit=2&exclude_types=Person,Concept").json()
    ids = {n["id"] for n in body["nodes"]}
    assert ids == {"a"}, "excluded types must not consume LIMIT slots"
    assert body["edges"] == []

    entity_query = next(q for q, _ in graph.seen if "MATCH (e:Entity" in q and "RETURN e.id AS id, e.name" in q)
    assert entity_query.index("$exclude_types") < entity_query.index("LIMIT")
    assert "Person" not in entity_query  # excluded values are bound as parameters, not inlined


def test_exclude_types_leaves_no_dangling_edges(monkeypatch):
    graph = ApiGraph(ENTITIES, EDGES)
    client = _client(monkeypatch, StubEngine(graph))
    body = client.get("/api/graph?exclude_types=Person").json()
    node_ids = {n["id"] for n in body["nodes"]}
    assert node_ids == {"a", "c"}
    for e in body["edges"]:
        assert e["source"] in node_ids and e["target"] in node_ids


def test_excluded_type_does_not_return_through_sparse_fallback(monkeypatch):
    # Only one edge inside the fetched set, so the sparse fallback runs and
    # would otherwise pull the excluded Person "d" back in as an outside node.
    graph = ApiGraph({"a": {"name": "Alpha", "type": "Project"}, "d": {"name": "Delta", "type": "Person"}},
                     [("a", "OWNED_BY", "d")])
    client = _client(monkeypatch, StubEngine(graph))
    body = client.get("/api/graph?exclude_types=Person").json()
    assert {n["id"] for n in body["nodes"]} == {"a"}
    assert body["edges"] == []


def test_excluded_type_does_not_return_through_episode_links(monkeypatch):
    graph = ApiGraph(ENTITIES, [], episodes=["ep1"],
                     mentions=[("a", "ep1"), ("d", "ep1")])
    client = _client(monkeypatch, StubEngine(graph))
    body = client.get("/api/graph?include_episodes=true&exclude_types=Person").json()
    ids = {n["id"] for n in body["nodes"]}
    assert "d" not in ids
    assert "ep1" in ids and "a" in ids
    assert all(e["source"] in ids and e["target"] in ids for e in body["edges"])
    assert not any(e["source"] == "d" for e in body["edges"])


def test_type_param_still_works_with_exclude(monkeypatch):
    graph = ApiGraph(ENTITIES, EDGES)
    client = _client(monkeypatch, StubEngine(graph))
    # Existing behaviour: type filters the fetched set; the sparse fallback may still add outside neighbours.
    assert {"b", "d"} <= {n["id"] for n in client.get("/api/graph?type=Person").json()["nodes"]}
    assert {n["id"] for n in client.get("/api/graph?type=Person&exclude_types=Person").json()["nodes"]} == set()
    # no exclude param: behaves as before
    assert {n["id"] for n in client.get("/api/graph").json()["nodes"]} == {"a", "b", "c", "d"}


def test_entity_edges_carry_endpoint_types(monkeypatch):
    graph = ApiGraph(ENTITIES, [], episodes=["ep1"], mentions=[])
    edges = [
        {"from": "Alpha", "to": "Beta", "source": "a", "target": "b", "type": "USES"},
        {"from": "Beta", "to": "Gamma", "source": "b", "target": "c", "type": "RELATED_TO"},
        {"from": "Alpha", "to": "ep1", "source": "a", "target": "ep1", "type": "MENTIONED_IN"},
    ]
    client = _client(monkeypatch, StubEngine(graph, context_edges=edges))
    out = client.get("/api/entity?name=Alpha").json()["context"]["edges"]
    assert [(e["from_type"], e["to_type"]) for e in out] == [
        ("Project", "Person"),
        ("Person", "Concept"),
        ("Project", "Episode"),
    ]


def test_mcp_context_payload_has_no_endpoint_types():
    # engine.context is shared with the MCP tool; its edges must not change shape.
    import asyncio

    async def go():
        engine = MemoryEngine(Settings())
        await engine.llm.close()
        await engine.embedder.close()
        await engine.graph.close()
        rows = [{"root_name": "Alpha", "from_id": "a", "from_name": "Alpha", "rel_type": "USES",
                 "to_id": "b", "to_name": "Beta", "target": "b", "neighbor": "Beta", "neighbor_type": "Person"}]

        class G:
            async def run(self, query, **params):
                return rows if query == Q.ENTITY_NEIGHBORHOOD else []

        engine.graph = G()
        return await engine.context("Alpha")

    data = asyncio.run(go())
    assert data["edges"] == [{"from": "Alpha", "to": "Beta", "source": "a", "target": "b", "type": "USES"}]
