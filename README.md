# yaml-graph-runtime (`ygr`)

**Write AI workflows in YAML instead of code.**

You describe the steps in a YAML file: what runs, in what order, and what happens next.
`ygr` runs them. Some steps call an LLM, some call a database or an API, some wait for a person
to say "yes".

It works the same way as [LangGraph](https://github.com/langchain-ai/langgraph), but you write
YAML, not Python.

## Try it in one minute

No LLM account needed. The model answers come from a script; the weather lookup is real.

```bash
pip install -e .
```
```bash
ygr run rain-alert --mock graphs/rain-alert/mock.yaml
```

## The idea in one picture

A workflow is a **graph**: boxes (**nodes**) connected by arrows (**edges**).

```
START → fetch → write → decide ──(rain)──→ remind → END
                           └──(no rain)───────────→ END
```

```yaml
nodes:
  fetch:  {type: tool,   tool: weather.py:forecast}      # call a Python function
  write:  {type: agent,  model: fast, input: "${fetch}"} # ask the LLM
  decide: {type: judge,  of: write}                      # a rule decides, not the LLM
  remind: {type: notify, of: decide, to: [slack]}        # send a message

edges:
  - [START, fetch]
  - [fetch, write]
  - [write, decide]
  - from: decide
    route:
      - {when: {path: decide.passed, eq: true}, to: remind}
      - {to: END}
  - [remind, END]
```

That's the whole idea. The rest of this page explains each part.

## Nodes: the steps

| type | what it does |
|---|---|
| `agent` | Asks an LLM. The LLM can use tools you allow. |
| `tool` | Calls one tool directly (a SQL query, an API). No LLM. |
| `function` | Runs your Python function. |
| `judge` | Checks a result with a fixed rule: "is this worth sending?" Can also skip repeats. |
| `notify` | Sends a message (log, Slack, or your own). |
| `approve` | Stops and waits for a person to say yes or no. |
| `interrupt` | Stops and waits for a person to answer anything. |
| `graph` | Runs another graph as one step. |

Every node saves its result under its own name, so later nodes can use it: `${fetch}`,
`${write.output}`.

## Edges: the order

| write | means |
|---|---|
| `[a, b]` | after `a`, run `b` |
| `[a, [b, c]]` | after `a`, run `b` and `c` **at the same time** |
| `[[b, c], d]` | run `d` after **both** `b` and `c` are done |
| `route:` | pick the next step by a condition (if / else) |
| `each:` | run a step once **per item** in a list, all at the same time |
| `goto:` | go to the step named in the data (the LLM can choose) |

`START` and `END` are the beginning and the end. An edge can point back to an earlier step to
make a loop, for example "rewrite until approved".

## State: the shared data

**State** is the data every step can read, like `${city}`. You can pass it in when you run:

```bash
ygr run rain-alert --input city=London
```

When two steps run at the same time and write to the same field, you choose how the values
combine:

```yaml
state:
  city: {default: Seoul}   # one value: the last write wins
  results: append          # a list: every write is added
  total: add               # a number: every write is added up
```

Other options: `merge` (dicts), `messages` (chat history), or your own Python function.

## Pausing for a person

An `approve` step stops the run and saves it. Later, maybe days later and from another machine,
someone answers and the run continues from where it stopped:

```bash
ygr run announce                  # stops at "review", prints a thread id
```
```bash
ygr approve announce THREAD_ID    # continues and publishes
```

## Threads: runs that remember

Each run has a **thread id**. Everything the run does is saved under it, step by step
(a **checkpoint** after every step). With the thread id you can:

- **continue** a paused run
- **retry** a failed run; only the failed steps run again
- **chat**: run again with the same thread id and the history is still there
- **look back** at every step: `ygr history`
- **go back in time**: rerun from any earlier step: `ygr replay`
- **fix the data** by hand and continue: `ygr update`

Where it is saved is up to you: memory, a local file, S3, DynamoDB, or your own class.
Describe each option in `stores/`, and pick one in `ygr.yaml`:

```yaml
store: ${env.YGR_STORE|file}     # stores/file.yaml on your machine, YGR_STORE=s3 on Lambda
```

## More things a step can do

```yaml
search:
  type: tool
  tool: api.search
  retry: 3          # try again if it fails
  cache: 6h         # reuse the answer for 6 hours
  update:           # also write to the shared state
    results: "${result}"
```

An `agent` can also have `memory: true`: it gets tools to save and read notes that last across
runs.

## LLMs and tools

- **LLMs:** AWS Bedrock, Anthropic, OpenAI, or any OpenAI-compatible server (for example
  Ollama). Name them once in `ygr.yaml` and use the name in graphs:
  ```yaml
  models:
    fast: {provider: bedrock, id: "${env.MODEL_ID}"}
  ```
- **Tools:** any Python function (its docstring becomes the description), or any
  [MCP](https://modelcontextprotocol.io) server.
- **Safety:** an agent can only use the tools listed on its node. An MCP server only exposes
  the tools in its `allow:` list. Secrets always come from environment variables (`${env.X}`).

## Folders

```
ygr.yaml          LLM names, and where everything else lives
graphs/<name>/    one folder per graph: graph.yaml, its rules, tools, mock script and tests
mcp/              MCP servers (one file each)
notify/           message channels (one file each)
stores/           storage options, one file each (file, s3, ...); ygr.yaml picks one
tools/  judges/   optional, shared by several graphs
ygr/              the engine (no business logic)
```

Add a graph = add a folder. Remove a graph = delete its folder.

## Commands

```
ygr validate                           check every file (no LLM call)
ygr draw GRAPH                         print the graph as a Mermaid diagram
ygr run GRAPH [--input k=v]            run it
    --mock FILE                        use scripted LLM answers
    --dry-run                          run, but don't send messages
    --stream updates|messages          show progress / LLM text as it comes
ygr approve|reject GRAPH THREAD        answer a paused run
ygr resume GRAPH THREAD --value JSON   answer an interrupt, or retry a failed run
ygr state GRAPH THREAD                 show a run's data
ygr history GRAPH THREAD               list its checkpoints
ygr replay GRAPH THREAD CHECKPOINT     rerun from a checkpoint
ygr update GRAPH THREAD --values JSON  edit a run's data
```

## From Python or AWS Lambda

```python
from ygr import Runtime

rt = Runtime(".")
run = rt.invoke("announce", {"topic": "..."})
if run.status == "interrupted":
    run = rt.resume("announce", run.thread_id, {"approved": True})
```

On Lambda, set the handler to `ygr.aws_lambda.handler` and `YGR_STORE=s3` (the disk does not survive):

```json
{"graph": "rain-alert", "input": {"city": "London"}}
```

## If you know LangGraph

| LangGraph | ygr |
|---|---|
| `StateGraph`, reducers | `state:` |
| `add_node` | `nodes:` |
| `add_edge`, `add_conditional_edges` | `edges:`, `route:` |
| `Send` | `each:` |
| `Command(goto=...)` | `goto:` |
| `interrupt()` | `approve` / `interrupt` nodes |
| checkpointer, `thread_id` | `stores/`, thread id |
| `get_state_history`, `update_state` | `ygr history`, `ygr update` |
| subgraphs | `graph` nodes |
| `RetryPolicy`, `CachePolicy` | `retry:`, `cache:` |
| `Store` | agent `memory:` |
| `stream_mode` | `--stream` |

Not included: LangGraph Studio/Platform and an HTTP server.

## Tests

```bash
python -m pytest -q
```

No network or LLM needed. Engine tests are in `tests/`; each graph's tests are in its own folder.

## License

MIT
