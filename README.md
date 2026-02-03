# ML Analysis MCP Server (STDIO-only)

An MCP (Model Context Protocol) server that provides deterministic machine-learning / data-analysis tools via a Node.js + Python bridge.

## Constraints (by design)

- **No LLM calls**: this server does not call any language model APIs.
- **Transport**: **STDIO only**.
- **File paths**:
  - `load_data.source` must be an **absolute file path**.
  - `export_data.path` must be an **absolute file path**.
  - You can optionally pass `allowed_dirs` (absolute directories) to enforce an allowlist for file IO.
- **Python dependency policy**: if you add/modify Python libraries, do so **inside a Python virtual environment** (venv) and pin versions in [`python/requirements.txt`](python/requirements.txt).

## Project layout

- Node/TypeScript MCP server: [`src/`](src/)
- Python bridge package: [`python/ml_mcp/`](python/ml_mcp/)
- Tests: [`tests/`](tests/)

## Setup

### 1) Install Node dependencies

```bash
cd /Users/mottzerella/Documents/MCP-servers/ML-toolbox
pnpm install
```

### 2) Create a Python venv and install Python dependencies

```bash
cd /Users/mottzerella/Documents/MCP-servers/ML-toolbox/python
python3 -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

### Optional Python extras

```bash
cd /Users/mottzerella/Documents/MCP-servers/ML-toolbox/python
. .venv/bin/activate

# Advanced finance / time-series tooling (optional grouping; many are already in requirements.txt)
pip install -e ".[advanced_finance]"

# MIC (maximal information coefficient) support for compute_nonlinear_dependencies
pip install -e ".[mic]"

# Deep learning tools (disabled unless ENABLE_DEEP_LEARNING_TOOLS=1)
python -m pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e ".[deep_learning]"
```

### 3) Build

```bash
cd /Users/mottzerella/Documents/MCP-servers/ML-toolbox
pnpm build
```

## Run (STDIO)

```bash
cd /Users/mottzerella/Documents/MCP-servers/ML-toolbox
node dist/index.js --transport=stdio
```

## Cursor MCP config (single-server, absolute paths)

This project requires a **single-server** config that uses:
- an **absolute `node` executable path**
- an **absolute path** to `dist/index.js`

Example `.cursor/mcp.json`:

```json
{
  "servers": {
    "ml-analysis": {
      "command": "/absolute/path/to/node",
      "args": ["/absolute/path/to/ML-toolbox/dist/index.js", "--transport=stdio"]
    }
  }
}
```

How to find your Node path:

```bash
which node
```

## Environment variables

This repo includes [`env.example`](env.example). Copy it to `.env` if you use environment variables:

```bash
cp env.example .env
```

Deep learning tools are disabled unless `ENABLE_DEEP_LEARNING_TOOLS=1` is set.

## Tests

### Unit tests

```bash
pnpm test
```

### Integration test fixture (required)

To run the integration workflow test, place a **real CSV** dataset at:

- [`tests/fixtures/sample_prices.csv`](tests/fixtures/sample_prices.csv)

Minimum requirement: a numeric `close` column. If you include a `date` column, the test will parse it as datetime.

