# Time-Aware Agent Harness

### ⏱ A Reference Implementation of Time-Aware Agent Loops in Python
*Companion repository for the Substack article [Stop After 10 Minutes](https://example.substack.com/p/stop-after-10-minutes) in the series "How Agents Understand Time".*

---

## What This Is

This repository is a clean, dependency-light reference implementation of a **time-aware agent harness** in Python. It demonstrates how to give LLM-based agents an accurate perception of time and enforce execution deadlines through a multi-layered harness, preventing runaway API costs, subagent black holes, and silent loops.

> [!NOTE]
> This repository uses the Anthropic Python SDK directly without heavy orchestrators (like LangChain or LlamaIndex) to keep the mechanics of time-perception and enforcement transparent and easy to trace.

---

## System Architecture

![Time-Aware Agent Harness Architecture Diagram](/Users/avani/Desktop/ai-projects/time-aware-harness/harness_architecture.png)

The harness coordinates several components to build a time-aware execution context:

```mermaid
graph TD
    A[User Prompt] --> B(Intent Parser)
    B -->|Regex / Haiku Fallback| C{Timeout parsed?}
    C -->|Yes| D[TimedAgentRunner]
    C -->|No| E[Default Timeout] --> D
    
    subgraph TimedAgentRunner [Harness Execution Context]
        D --> F(Start Session Clock)
        F --> G(Spawn Watchdog Thread)
        F --> H(TimeInjector)
        
        subgraph Watchdog Thread
            G --> I[Sleep until Deadline]
            I -->|Deadline reached| J(Set Shutdown Event)
        end
        
        subgraph Agent Turn Loop
            H --> K(Build <time-status> Block)
            K --> L(Call Anthropic API)
            L -->|APITimeoutError / Deadline Exceeded| M(Trigger Graceful Shutdown)
            L -->|Success| N{stop_reason == tool_use?}
            N -->|Yes| O(SubagentRunner)
            N -->|No| P(Continue / Complete)
        end
    end
    
    O -->|Subagent Budget Allocation| Q[Child TimedAgentRunner]
    M --> R[Inject System Reminder]
    R --> S[Final Summary Call - No Tools]
    S --> T[AgentResult Session Report]
    P --> T
```

---

## Core Concepts & Modules

### 1. The Semantic Layer (`harness/time_injector.py`)
LLMs do not have an internal clock. The semantic layer gives the agent a clock by building an XML-style `<time-status>` block and prepending it to the message payload before every model turn.

* **Urgency Thresholds**:
  As the remaining time decreases, the injector appends warnings to guide model behavior:
  * **Normal** (Remaining > 5m): Normal operations.
  * **Winding Down** (Remaining < 5m): `— Begin winding down new sub-tasks.`
  * **Wrapping Up** (Remaining < 2m): `— Start wrapping up and summarizing findings.`
  * **Final Minute** (Remaining < 1m): `⚠️ FINAL MINUTE — wrap up now.`

* **Example Status Block Injected to Model**:
  ```xml
  <time-status>
  Session started: 14:32:10
  Elapsed: 3m 44s
  Remaining: 6m 16s
  </time-status>
  ```

---

### 2. The Enforcement Layer (`harness/agent_runner.py`)
Owns the deadline session clock. It manages the main execution loop and protects the system using two mechanisms:
1. **Watchdog Thread**: Runs a daemon thread that sleeps until the deadline and raises a shutdown signal (`_shutdown_event`) if the agent has not completed.
2. **Graceful Shutdown**: When a timeout is triggered, the runner strips all tools from the agent context (preventing final tool-calling loops) and injects a final system instruction:
   ```xml
   <system-reminder>
   TIME LIMIT REACHED. You have used 10m 2s.

   STOP all current work immediately. Do not start any new searches,
   file reads, or tool calls.

   Provide a final summary of:
   1. What you accomplished
   2. What you found
   3. What remains incomplete

   Keep your summary under 300 words.
   </system-reminder>
   ```

---

### 3. Subagent Budget Propagation (`harness/subagent_runner.py`)
Prevents parent loops from hanging indefinitely on runaway child tasks (the *Subagent Black Hole*).
* **Budget Slice Calculation**:
  When spawning subagents, the parent calculates its remaining time, subtracts a buffer (e.g., 30s), and scales it by a fraction (default: `40%`).
* **Concurrent Division**:
  When running multiple subagents concurrently via `spawn_many()`, the budget slice is divided **equally** among the subagents to guarantee safety. If the remaining time is less than the buffer, subagent execution is skipped.

---

### 4. Intent Parser (`harness/intent_parser.py`)
Extracts a time constraint in seconds from a user's natural language prompt.
* **Stage 1 (Regex Fast Path)**: Parses common patterns like `"stop after 10 minutes"`, `"half an hour max"`, `"1.5 hours"`, or wall-clock targets like `"by 3:30 pm"`. Ranges (e.g., *"5 to 10 minutes"*) resolve to the upper bound.
* **Stage 2 (Model Fallback)**: If regex patterns yield no match, it queries `claude-haiku-4-5-20251001` with a tightly constrained JSON formatting prompt to extract the duration.

---

## Quickstart

### 1. Setup Environment
```bash
# Clone the repository
git clone https://github.com/alwaysavani/time-aware-harness.git
cd time-aware-harness

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Demo (Mock Mode)
Run the pre-built CLI demo immediately without setting up Anthropic credentials. Mock Mode simulates turns, tool calls, subagents, and watchdog deadlines in seconds:
```bash
python3 -m demo.run_demo --mock --scenario subagent
```

### 3. Run with Real Models
To execute real API calls with Claude:
```bash
# Copy env example and configure API key
cp .env.example .env
# Open .env and add your ANTHROPIC_API_KEY

# Run the demo scenario on live models
python3 -m demo.run_demo --scenario subagent
```

---

## Running Scenarios

The `demo/scenarios.py` module defines several pre-configured testing scenarios:

| Scenario | Description | Configured Timeout | Command |
|---|---|---|---|
| `quick` | Summarizes transformers. | 2 minutes | `python3 -m demo.run_demo --mock --scenario quick` |
| `medium` | Researches RAG systems. | 5 minutes | `python3 -m demo.run_demo --mock --scenario medium` |
| `subagent` | Spawns concurrent subagents. | 8 minutes | `python3 -m demo.run_demo --mock --scenario subagent` |
| `natural` | Timeout parsed dynamically from text. | 30 minutes | `python3 -m demo.run_demo --mock --scenario natural` |

### Forcing a Watchdog Timeout
To witness the watchdog thread interrupt the agent and trigger the graceful shutdown sequence, run a custom prompt with an ultra-short timeout:
```bash
python3 -m demo.run_demo --mock --prompt "Summarize time harnessing." --timeout 1
```

---

## Integrating Into Your Code

To integrate the timed harness into your own agent loop:

```python
import os
import anthropic
from harness import TimedAgentRunner, parse_timeout

# 1. Parse budget from the prompt
user_prompt = "Perform a security audit of code.py. Stop after 10 minutes."
timeout_seconds = parse_timeout(user_prompt) or 600.0

# 2. Initialize the runner
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
runner = TimedAgentRunner(
    timeout_seconds=timeout_seconds,
    grace_period_seconds=30.0,
    client=client
)

# 3. Execute the loop
result = runner.run(
    system_prompt="You are a senior security researcher.",
    initial_prompt=user_prompt
)

# 4. Check results
if result.timed_out:
    print(f"⚠️ WATCHDOG INTERVENED. Summary: {result.final_summary}")
else:
    print(f"✅ Completed naturally in {result.elapsed_seconds:.1f}s.")
```

---

## Project Structure

```
time-aware-harness/
│
├── README.md
├── requirements.txt
├── .env.example
│
├── harness/
│   ├── __init__.py
│   ├── time_injector.py        # Semantic layer: builds <time-status> blocks
│   ├── agent_runner.py         # Enforcement layer: loop + watchdog thread
│   ├── subagent_runner.py      # Budget propagation for spawned subagents
│   └── intent_parser.py        # Extracts timeout from natural language
│
├── demo/
│   ├── run_demo.py             # End-to-end demo with visible turn output
│   └── scenarios.py            # Pre-built demo scenarios of varying complexity
│
└── tests/
    ├── test_time_injector.py   # Unit tests for time injector
    ├── test_intent_parser.py   # Unit tests for intent parser
    └── test_enforcement.py     # Unit tests for watchdog, shutdown, subagents
```

---

## What's Next

The next article in the series focuses on **Cross-Session Memory and State Recovery**. Check back here for updates when the next companion module and state reconstruction tools are released!
