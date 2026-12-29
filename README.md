# Mnemosyne

Shared GraphRAG memory MCP server for 3 Hermes agents. Fully local -- no data leaves the network.

## Architecture

```
Machine 1 (HOST: this PC)         Machine 2         Machine 3
+--------------------------+    +-------------+    +-------------+
| Neo4j (Docker)           |    | Hermes      |    | Hermes      |
| Ollama (native)          |<---| Agent       |    | Agent       |
| MCP server (Python)      | MCP| (client)    |    | (client)    |
|   Port 8080              |    +-------------+    +-------------+
+--------------------------+
```

- Machine 1 runs everything. Machines 2 & 3 are pure MCP clients.
- Neo4j handles graph + vector + full-text in one container.
- Ollama runs natively (not Docker) for simplicity.
- MCP is Hermes's native protocol -- agents get memory tools as first-class capabilities.

## Quick Start

```bash
# 1. Clone and configure
git clone https://github.com/DarylAndrian/Mnemosyne.git
cd Mnemosyne
cp .env.example .env
# Edit .env with your passwords

# 2. Start Neo4j
docker compose up -d

# 3. Install Python deps
uv venv .venv
uv pip install -r requirements.txt

# 4. Start the server
python -m server.main
```

The server starts on `http://0.0.0.0:8080/mcp`. Health check at `/health`.

## Memory Graph Frontend

An Obsidian-style graph viewer is served at `http://<HOST_IP>:8080/` (same port as MCP).

- Solar-system graph: the most connected entity is the centre, other well-connected ones orbit it, and the rest are moons of the one they belong to; colored by type, sized by number of connections
- Click a node: its connections light up; aliases, facts, episodes, 1-3 hop neighborhood
- Double-click: expand neighborhood
- Search bar: hybrid RAG search (same pipeline as the `recall` tool)
- Type buttons hide or show each entity type (episodes start hidden); hidden types do not count toward the node limit, which is in Settings
- Keyboard: focus the graph, then arrows move between dots, Enter expands, + and - zoom
- Paste `MCP_API_KEY` or an agent token in Settings to unlock API calls
- Works on phones: the details panel moves to the bottom
- Light and dark themes: follows your system until you pick one in Settings

Front-end versions, and how to go back to one, are in [frontend/CHANGELOG.md](frontend/CHANGELOG.md).

No build step and no internet needed -- plain HTML/JS with vis-network vendored in
`frontend/vendor/`. The API endpoints (`/api/graph`, `/api/entity`, `/api/recall`,
`/api/episodes`, `/api/stats`) require the same Bearer token as MCP; static files are public.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j bolt URI |
| `NEO4J_USER` | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | (required) | Neo4j password |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama API URL |
| `EXTRACT_MODEL` | `HammerAI/gemma-4-26b-a4b-heretic` | LLM for entity extraction |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model (768-dim) |
| `MCP_HOST` | `0.0.0.0` | Bind address |
| `MCP_PORT` | `8080` | Listen port |
| `MCP_API_KEY` | (required) | Shared API key for auth |

## Agent tokens (local only - never committed)

Per-agent Bearer tokens live in `agent-tokens.json` at the repo root. That
file is **gitignored and untracked** - it is local to this host only.

- Do not `git add` it. Do not copy token values into commits, PRs, issues,
  chat or logs.
- `agent-tokens.example.json` is the committed template (fake entry only).
- Manage tokens with:

```bash
python server/agent_tokens.py list
python server/agent_tokens.py create <name> [display_name]   # agent_id becomes hermes-<name>
python server/agent_tokens.py revoke <token>
```

- The token path defaults to `<repo root>/agent-tokens.json` and can be moved
  with `AGENT_TOKENS_FILE=/some/where/agent-tokens.json`.
  **Set it wherever you launch the server** (pm2 env or your shell). The CLI
  does not read `.env`, so if you set it only there the CLI would edit a
  different file than the server uses - set it in one place, the launcher's
  environment.

### Pre-commit secret guard (enable after cloning)

The repo ships a hook at `.githooks/pre-commit` that refuses to stage
`agent-tokens.json`, `.env`, and anything containing a live-looking token.
Git does not run hooks from a cloned repo automatically - turn it on once:

```bash
git config core.hooksPath .githooks
```

It never blocks a normal change. If you ever need to bypass a false
positive after reviewing the diff: `git commit --no-verify`.

History note: this file was committed in `3efd3db` (2026-08-21) and stayed
public until 2026-11-23. Both tokens it exposed were rotated that day and
now return 401. The old copies remain in git history; until history is
scrubbed or the repo is made private, treat any token found there as dead.

## MCP Tools

### `remember(content, agent_id, session_id?, tags?, request_id?)`

Store a memory. Returns immediately with `episode_id` and `processing: true`;
entity/relationship/fact extraction and embedding run in the background.
Detects conflicts with existing facts.

### `episode_status(episode_id)`

Check the background processing status of a stored episode:
`pending`, `processed`, `failed`, or `not_found`.

## Latency & Retries (read this before integrating)

- **`remember` returns in milliseconds.** The DB write happens first; the slow
  part (LLM extraction + embeddings, 10-20s on CPU-only hosts) runs in the
  background. No client timeout issues.
- **Always send a `request_id`** (a UUID per logical store intent). If your
  client times out and retries with the same `request_id`, the server returns
  the original episode (`deduplicated: true`) instead of creating a duplicate.
  Idempotency keys never expire.
- **Automatic dedup**: identical content (SHA-256 of normalized text) or
  near-identical content (>= 97% token overlap) stored within a 5-minute
  window returns the existing episode with `deduplicated: true`.
- Use `episode_status` to poll background completion if your agent needs
  extracted entities/facts to be ready; full-text recall works immediately,
  vector recall once embedding completes.

### `recall(query, top_k?, agent_id?)`

Hybrid RAG search: vector similarity + keyword + graph neighborhood expansion.
Fused with recency and access-count boosts.

### `context(entity_name, depth_limit?)`

Graph neighborhood traversal. Returns all edges connected to an entity within
1-3 hops.

### `resolve(entity_a, entity_b)`

Merge duplicate entities. Re-points all edges, keeps both names as aliases.

### `forget(memory_id)`

Soft-delete an episode. Preserves provenance.

## Agent Configuration

Add to your Hermes config:

```json
{
  "mcpServers": {
    "mnemosyne": {
      "url": "http://<HOST_IP>:8080/mcp",
      "headers": {
        "Authorization": "Bearer <MCP_API_KEY>"
      }
    }
  }
}
```

## Infrastructure

- **Neo4j 5.26** (Community) -- graph + vector + full-text in one container
- **Ollama 0.32+** -- HammerAI/gemma-4-26b-a4b-heretic (extraction) + nomic-embed-text (embeddings)
- **Python 3.11+** -- FastMCP server with Streamable HTTP transport
- **Docker Compose** -- Neo4j only (Ollama stays native)

## Development

```bash
# Run integration tests (requires live stack)
.venv/Scripts/python.exe -c "from tests.test_integration import *; ..."
```

## License

MIT

## Auto-deploy

Pushes to `main` deploy automatically via GitHub webhook
(`POST /api/deploy/webhook`, HMAC-SHA256 verified). A detached finisher
pulls, restarts the pm2 process, polls `/health`, and auto-rolls back to
the previous commit if the new code fails its health check within 120s.
Check `GET /api/deploy/status` for the last deploy state.
