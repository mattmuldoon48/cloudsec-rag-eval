# Optional live generation in V2.5

These two adapters run in the Python server. For direct GGUF inference, see the [V2.5 setup](cloudsec_v25.md). The standalone site has no provider credentials or generation endpoint. Install the project and [local retrieval model](cloudsec_v23.md) first. Starting an adapter does not issue a generation request.

## Ollama on this machine

Install a local chat model in Ollama and use its exact model ID. For example, if `qwen3.5:9b` is installed, start the app from the project root.

```bash
python scripts/app_v25.py --enable-live --provider ollama --model qwen3.5:9b
```

The adapter sends the question, selected notes and instructions to `http://127.0.0.1:11434/api/chat`. It ignores proxy and host overrides and refuses model tags ending in `:cloud` or `-cloud`. The local daemon controls where computation runs. For local-only inference, set `OLLAMA_NO_CLOUD=1` in **the daemon’s environment**, restart Ollama and confirm its cloud features are disabled. See [Ollama’s FAQ](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features).

The [chat request](https://docs.ollama.com/api/chat) sends system and user messages, disables streaming and thinking, sets temperature to zero and uses [num_predict](https://docs.ollama.com/modelfile) to limit output. Choose a model that accepts these settings. The client expects one complete assistant message with a normal stop reason. It never pulls models.

## OpenAI Responses

A remote generation sends your instructions, question and selected notes to OpenAI. API usage may incur charges. Use only data you intend to send and a model ID available to your API project. Set `OPENAI_API_KEY` in the server process environment using your normal secret-management method. Keep the key out of command arguments, the model ID, browser code, exported files and source control.

```bash
python scripts/app_v25.py --enable-live --provider openai --allow-remote --model YOUR_MODEL_ID
```

The adapter uses the [OpenAI Python SDK](https://github.com/openai/openai-python) with the official Responses endpoint. It disables automatic retries and requests `store=False` for each independent call. It sends no conversation or prior response ID. See [conversation state](https://developers.openai.com/api/docs/guides/conversation-state) and [data controls](https://developers.openai.com/api/docs/guides/your-data) for the scope of the storage setting. It does not guarantee zero retention. Keep verbose SDK logging off when handling sensitive data.

## Failure handling

Both clients use fixed destinations, reject redirects and stop on HTTP errors. Connection timeout is 10 seconds, and read timeout is 120 seconds of inactivity. They reject unexpected content types, responses over 512 KiB, empty answers, tool calls, incomplete generation, and answer text over 16 KiB. Only final text goes to the app. A rejected generation can still incur charges. A syntactically complete answer can still be wrong.

The adapter tests replace the HTTP transport, use a fake key and exercise real request serialization. They require no running daemon, credentials or paid calls. The SDK path was checked with `openai==1.109.1`.

```bash
python -m pytest -q tests/test_v25_providers.py
```
