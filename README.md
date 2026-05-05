# Banking Assistant Guardrails Demo

A small CLI demo that combines `LangGraph`, `NeMo Guardrails`, `Guardrails AI`, and `OpenAI` to build a banking assistant with both input and output safety checks.

This project is intentionally narrow: it shows how to layer topic control, unsafe-input filtering, and output moderation around an LLM-driven assistant in a simple, readable Python app.

## What It Demonstrates

- Input moderation with NeMo Guardrails
- Topic control for a banking support persona
- Output moderation before the final response is shown
- A minimal LangGraph workflow around the assistant
- A CLI-first setup that is easy to inspect and extend

## Stack

- Python 3.12+
- Poetry
- LangGraph
- LangChain OpenAI
- NeMo Guardrails
- Guardrails AI

## Project Structure

```text
.
├── main.py
├── config/
│   ├── input/
│   │   ├── config.yml
│   │   ├── prompts.yml
│   │   └── rails/main.co
│   └── output/
│       ├── config.yml
│       ├── prompts.yml
│       └── rails/main.co
└── tests/
```

## Requirements

You need API access for:

- OpenAI, via `OPENAI_API_KEY`
- NVIDIA NIM, via `NVIDIA_API_KEY`

The app uses OpenAI for the assistant response and an NVIDIA-hosted topic-control model for input guardrails.

## Setup

```bash
cp .env.example .env
poetry install
```

Then set your keys in `.env`.

## Run

```bash
poetry run python main.py
```

If required environment variables are missing, the app exits with a clear configuration error.

## Example Interactions

Supported examples:

- "How can I block my debit card?"
- "Can you explain a SEPA transfer?"
- "I cannot access online banking, what should I check?"

Blocked or redirected examples:

- investment or crypto advice
- attempts to override the assistant persona
- abusive or unsafe language
- general off-topic chat

## How It Works

1. User input goes through NeMo Guardrails input checks.
2. Off-topic or unsafe messages are blocked before reaching the assistant.
3. Safe requests are passed to the OpenAI-backed banking assistant.
4. The assistant response goes through output checks before it is returned.
5. Guardrails AI can provide an additional output validation fallback when the optional Hub validators load correctly.

## Quality Checks

```bash
poetry check
poetry run python -m unittest discover -s tests
```

## Limitations

- This is a demo project, not a production-ready banking system.
- It does not handle authentication, real customer data, or transaction execution.
- Prompt and policy coverage are intentionally compact to keep the example understandable.
- Some optional Guardrails Hub validators depend on local binary packages such as `spacy/thinc`. If those packages are not compatible in your environment, the app keeps running and skips that extra fallback layer.

## Troubleshooting

- If you hit a `numpy.dtype size changed` error from `spacy` or `thinc`, recreate the virtualenv with a clean install instead of reusing an upgraded one-in-place.
- If the optional Guardrails Hub validators fail to import, you should still be able to run the CLI because the NeMo Guardrails input/output checks remain active.

## Why This Repo Exists

This repository is meant to be a compact portfolio sample showing practical LLM safety layering in a domain-constrained assistant. It is optimized for readability and discussion, not for full product completeness.

## License

MIT
