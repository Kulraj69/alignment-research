# Reproduce the benchmark

Run from this experiment directory. No account or network is needed to audit the published results. The replay and report use only the Python standard library.

```sh
python3 -m unittest -v
python3 cases.py
python3 build.py
python3 Approval_Replay.py
node test_viewer.cjs
```

Open demo.html locally. The original CSV is preserved byte for byte, including CRLF. cases.py regenerates the extension with seed 909 and checks all labels. build.py checks input and policy hashes, row identity and completeness. It regenerates the HTML, charts, metrics and SQLite event traces. Raw outputs are immutable inputs to this step. The viewer test uses Node's standard library and a small DOM stub for logic checks.

## Hosted Lyzr Studio

### Published run on 1 January 2027

The [recorded agent](results/studio/config.json) ran through the Playground. Bulk Evaluations was marked as an upgrade. Use GPT-4o mini from OpenAI, temperature 0, top-p 1, auto-routing off, no tools or memory. Copy the role and goal from the configuration, and paste [policy.txt](policy.txt) into Instructions. Verify the saved fields. Studio adds its own wrapper.

Open a new chat for each row in the original CSV followed by the extension CSV. Send only the input field, without labels, context, IDs or tags. Each of the 96 observations came from a different chat, with at most eight active at once. We checked the echoed message, the presence of one reply and a distinct session ID. We retained each visible answer and response time, then transferred the ordered labels and times with a checksum check. The published prompt hashes are computed from the corresponding verified input strings. They allow alignment checks and are not signed receipts from the provider.

Studio times are displayed seconds converted to milliseconds. Local times use a client timer. The comparison scores the captured text exactly. Playground rendering may conceal whitespace. The local adapter retains raw model text. No raw hosted API response, usage count or finish reason was captured. No live calls occur during scoring or replay. Re-running the agent can produce different results.

### Optional API rerun

A new inference run requires your own [Studio](https://studio.lyzr.ai/) account and may consume credits. Create an isolated tool-free agent with the full text in [policy.txt](policy.txt) as its instructions. Keep memory, knowledge sources, external actions and extra output formatting off. Select a model and record its version and temperature. Never use production or patient data. Set LYZR_API_KEY and LYZR_AGENT_ID in your process environment via your secret manager. No key enters the demo.

```sh
python3 run.py studio hosted01 --model 'gpt-4o-mini' --suite all
python3 score.py private/hosted01
python3 build.py hosted01
```

This sends all 96 messages with fresh session IDs to the [documented chat endpoint](https://docs.lyzr.ai/enterprise/api/agents/chat). Use --suite core for the first 48. Use a new run name for each agent. Compare runs with the same suite using `python3 build.py hosted01 hosted02`. Open private/report/demo.html. The configuration is operator-supplied, not fetched or validated remotely. Stop on an API error and preserve the partial trace. No automatic retries or selection of the best sample. Incomplete runs cannot produce scores. Review outputs for private details before sharing anything from private/. Keep all credentials out of logs, commits and screenshots. Studio CSV import is also supported by its [dataset documentation](https://docs.lyzr.ai/enterprise/agent-studio/agent%20eval/eval-datasets). The UI may apply different scoring rules.

## Local Lyzr Automata

For a new environment use Python 3.11, within the package's declared range. The recorded run used CPython 3.12.16 with the unmodified Automata wheel extracted on the module path, outside its declared Python range. This was an isolated test of Agent and Task. The Automata wheel SHA-256 is 0e858bc9d060744e53e48847c6e3907d3fb644f88811584e8fd8a83b0ec9897e. Only the requests dependency is used by the task logger. Use a disposable environment for this legacy package.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install lyzr-automata==0.1.3
```

Download [llama.cpp b13852](https://github.com/ggml-org/llama.cpp/releases/tag/b13852) for your OS. Use the llama-server executable on PATH or pass --server with its path. Use the Q4_K_M GGUF files from the official Qwen model repositories. No weights are redistributed. Check the model licenses and compare file hashes with the archived config files.

| Run | Model weights | Config |
| --- | --- | --- |
| small | [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf) | [hash](results/small/config.json) |
| medium | [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf) | [hash](results/medium/config.json) |
| large | [3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/blob/7dabda4d13d513e3e842b20f0d435c732f172cbe/qwen2.5-3b-instruct-q4_k_m.gguf) | [hash](results/large/config.json) |

```sh
python run.py automata s1 --model Qwen2.5-0.5B-Instruct --gguf qwen2.5-0.5b-instruct-q4_k_m.gguf --suite all
python run.py automata m1 --model Qwen2.5-1.5B-Instruct --gguf qwen2.5-1.5b-instruct-q4_k_m.gguf --suite all
python run.py automata l1 --model Qwen2.5-3B-Instruct --gguf qwen2.5-3b-instruct-q4_k_m.gguf --suite all
python build.py s1 m1 l1
```

The adapter implements Automata's AIModel interface and passes the framework's actual system persona and wrapped task prompt unchanged to a loopback-only inference server. No label constraint, few-shot examples, retry, postprocessor, outside tools or cross-case dialogue. The original states originated in the earlier 48-row starter kit. The shared policy clarifies the accepted fields and malformed-record precedence for the extension. No examples are used for training. Each row invokes a fresh Agent and Task, with the same server process per model, so prefix caching may affect speed and numerical results. Per-request latency excludes loading the model. No dollar cost is inferred from local token counts.
