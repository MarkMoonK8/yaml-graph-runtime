# yaml-graph-runtime (`ygr`)

**LangGraph is the core, but you never write LangGraph code. Everything runs from four kinds of definitions:**

| you write | it says | in |
|---|---|---|
| `graph.yaml` | **the order**: which step runs, and what comes next | short YAML |
| `rules.md` | **the thinking**: how to judge, what to write | plain words |
| `skills/` | **the doing**: look something up, send a message | instructions, and code if needed |
| `mcp/` | **the connections**: databases and tools the steps may use | a few lines of YAML |

The engine (`ygr/`) turns these into a [LangGraph](https://github.com/langchain-ai/langgraph) graph and
runs it. It only controls the flow and holds no business logic, so a new graph never changes the engine.

## Try it in one minute

No LLM account needed. The model answers come from a script; the weather lookup is real.

```bash
pip install -e .
```
```bash
ygr run rain-alert --mock graphs/rain-alert/mock.yaml
```

With a real model, set your own [Claude API key](https://platform.claude.com/) (no key is included):

```bash
export ANTHROPIC_API_KEY=your-key
```
```bash
ygr run rain-alert --input city=London
```

## Add a graph

Make a folder with two files. This is `graphs/rain-alert`:

`rules.md`: how to judge, in plain words, in any language.

```markdown
You help people decide whether to carry an umbrella tomorrow.

- Rain is expected when tomorrow's precipitation probability is 50% or more,
  or the expected precipitation is 1 mm or more.
- Write one friendly sentence in English.
```

`graph.yaml`: what to look at and what to do next.

```yaml
params:
  city: Seoul

nodes:
  forecast: {skill: weather, input: {city: "${city}"}}
  judge:    {rules: rules.md}
  remind:   {skill: log}

edges:
  - [forecast, judge]
  - {from: judge, to: remind, when: rain is expected tomorrow}
```

Check it with `ygr validate`, then try it with `ygr run rain-alert --dry-run`.

**Nodes**, by what they do:

| write | does |
|---|---|
| `clickhouse: SELECT ...` | runs a query (any server in `mcp/` with a `query:` line works the same way) |
| `rules: rules.md` | asks the LLM. It is given the results of the nodes before it. Also `model:`, `tools:`, `skills:` |
| `skill: slack` | does anything else: runs a skill's code with the text of the node before it, or with an `input:` (a text or named values) |

`for_each: file.yaml` runs a node once per item of a list, as `${item}`. `retry:` and `cache:` work on
every node. `params:` at the top gives values to use as `${name}`.

**Edges**:

| write | means |
|---|---|
| `[a, b]` | after `a`, run `b` |
| `[[a, b], c]` | run `c` after both |
| `{from: a, to: b, when: <in words>}` | the LLM in `a` decides by its rules whether to go on to `b` |
| `once: 30m` | go this way at most once in 30 minutes for the same thing |

Examples: `graphs/rain-alert` (look, judge, tell) and `graphs/announce` (write, wait for a person, publish).

## Skills

A skill is a folder in `skills/`: instructions for the LLM, and code if it does something.

| skill | what it holds |
|---|---|
| `skills/weather/` | `SKILL.md`; `forecast.py`: looks up tomorrow's forecast for a city |
| `skills/log/` | `SKILL.md`: how to write; `write.py`: writes the message to the log |
| `skills/slack/` | `SKILL.md`: settings and Slack formatting; `send.py`: posts the message |

The LLM before a skill node reads that skill's instructions too. To send somewhere else, or to do
something else (open a ticket, call an API), add a folder and lead an edge to it:

```
skills/mail/SKILL.md     ---
                         run: send.py:send
                         config: {to: "${env.MAIL_TO}"}
                         ---
                         Plain text only.          ← given to the LLM
skills/mail/send.py      def send(config, text): ...
```

A skill that sends or changes something puts `dry_run: ${dry_run}` in its config and does nothing when it is true.

# More

You only need this part for loops, a person's approval, several agents and the like.

## Nodes: the steps

Usually the type is clear from what you write. It can also be given as `type:`.

| type | what it does |
|---|---|
| `agent` | Asks an LLM (`rules:`). The LLM can use the `tools:` you allow. |
| `tool` | Calls one MCP tool directly (a SQL query). No LLM. |
| `skill` | Runs a skill's code. |
| `approve` | Stops and waits for a person to say yes or no. |
| `interrupt` | Stops and waits for a person to answer anything. |
| `graph` | Runs another graph as one step. |

Every node saves its result under its own name, so later nodes can use it: `${forecast}`,
`${judge.text}`.

## Edges: the order

| write | means |
|---|---|
| `[a, b]` | after `a`, run `b` |
| `[a, [b, c]]` | after `a`, run `b` and `c` **at the same time** |
| `[[b, c], d]` | run `d` after **both** `b` and `c` are done |
| `route:` | pick the next step by a condition (if / else) |
| `each:` | run a step once **per item** in a list, all at the same time |
| `goto:` | go to the step named in the data (the LLM can choose) |

`START` and `END` are the beginning and the end. You can leave them out: a node nothing leads to starts
the graph, and a node that leads nowhere ends it. An edge can point back to an earlier step to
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

Other options: `merge` (dicts) and `messages` (chat history).

A field can also start from a file in the graph folder (YAML/JSON parsed, anything else as text):

```yaml
state:
  places: {file: places.yaml}     # e.g. a list to fan out over: {from: START, each: places.cities, ...}
```

## Pausing for a person

An `approve` step stops the run and saves it. Later, maybe days later and from another machine,
someone answers and the run continues from where it stopped:

```bash
ygr run announce --mock graphs/announce/mock.yaml                  # stops at "review", prints a thread id
```
```bash
ygr approve announce THREAD_ID --mock graphs/announce/mock.yaml    # continues and publishes
```

To tell someone that a run is waiting, put a skill node before the `approve` node.
`graphs/remediate.yaml.example` shows a bigger example: a supervisor, a loop and a pause before a fix.

## Threads: runs that remember

Each run has a **thread id**. Everything the run does is saved under it, step by step
(a **checkpoint** after every step). With the thread id you can:

- **continue** a paused run
- **retry** a failed run; steps that had finished do not run again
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
  skill: weather
  input: {city: London}
  retry: 3          # try again if it fails
  cache: 6h         # reuse the answer for 6 hours
  update:           # also write to the shared state
    results: "${result}"
```

An `agent` can also have `memory: true`: it gets tools to save and read notes that last across
runs.

## LLMs and tools

- **LLMs:** Claude (Anthropic API) by default; also AWS Bedrock, OpenAI, or any OpenAI-compatible
  server (for example Ollama). Name them once in `ygr.yaml` and use the name in graphs:
  ```yaml
  models:
    fast: {provider: anthropic, id: claude-haiku-5-5, api_key: "${env.ANTHROPIC_API_KEY}"}
  ```
  `prompt_cache: 1h` keeps the rules and tables in the provider's cache between runs, which makes that
  part of the input much cheaper. Use it for graphs that run at least once an hour (or `5m`).
- **Tools:** any [MCP](https://modelcontextprotocol.io) server.
- **Safety:** an agent can only use the tools listed on its node. An MCP server only exposes
  the tools in its `allow:` list. Secrets always come from environment variables (`${env.X}`).

## Folders

```
ygr.yaml          LLM names, and where everything else lives
graphs/<name>/    one folder per graph: graph.yaml and rules.md (optional: tables, mock script, tests)
mcp/              MCP servers (one file each)
skills/           what a graph can do, such as weather and slack (one folder each)
stores/           storage options, one file each (file, s3, ...); ygr.yaml picks one
ygr/              the engine: nodes, edges and skills on LangGraph, no business logic
```

Add a graph = add a folder. Remove a graph = delete its folder.

## Commands

```
ygr validate                           check every file (no LLM call)
ygr draw GRAPH                         print the graph as a Mermaid diagram
ygr run GRAPH [--input k=v]            run it
    --mock FILE                        use scripted LLM answers
    --dry-run                          run, but send nothing (each skill decides what to leave out)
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

A failed run ends the Lambda with an error, so it shows in the function's error count.

## If you know LangGraph

Each graph becomes a LangGraph `StateGraph`, and LangGraph runs it.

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
