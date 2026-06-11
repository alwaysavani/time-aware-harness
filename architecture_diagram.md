# Low-Level Architecture: Time-Aware Agent Harness

This document provides a detailed, low-level architectural view of the `time-aware-harness` repository. It outlines class structures, method invocations, thread synchronization, and message flow.

---

## 1. Class Design & API Blueprint

The repository contains three primary classes and one standalone utility module. Here is their UML-style specification showing relationships and internal methods:

```
┌────────────────────────────────────────────────────────────────────────────┐
│                             intent_parser.py                               │
├────────────────────────────────────────────────────────────────────────────┤
│ + parse_timeout(prompt: str) -> Optional[float]                            │
│ └─ _parse_regex(prompt: str) -> Optional[float]                            │
│ └─ _parse_model(prompt: str) -> Optional[float]                            │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      │
                                      │ (instantiates timeout)
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                             TimedAgentRunner                               │
├────────────────────────────────────────────────────────────────────────────┤
│ - timeout_seconds: float                                                   │
│ - grace_period_seconds: float                                              │
│ - model: str                                                               │
│ - client: anthropic.Anthropic                                              │
│ - _shutdown_event: threading.Event                                         │
│ - time_injector: TimeInjector                                              │
├────────────────────────────────────────────────────────────────────────────┤
│ + run(system_prompt, initial_prompt, tools, tool_executor) -> AgentResult  │
│ - _watchdog() -> None (daemon thread)                                      │
│ - _graceful_shutdown(messages, system_prompt) -> Tuple[list, str]          │
└───────────────────┬──────────────────────────────────┬─────────────────────┘
                    │                                  │
                    │ (instantiates)                   │ (spawns in tool use)
                    ▼                                  ▼
┌───────────────────────────────────────┐  ┌─────────────────────────────────┐
│             TimeInjector              │  │         SubagentRunner          │
├───────────────────────────────────────┤  ├─────────────────────────────────┤
│ - _session_start: float               │  │ - parent_deadline: float        │
│ - _deadline: float                    │  │ - max_budget_fraction: float    │
├───────────────────────────────────────┤  │ - parent_buffer_seconds: float  │
│ + build_status_block() -> str         │  │ - max_concurrent: int           │
│ + wrap_message(content) -> str        │  ├─────────────────────────────────┤
│ + get_urgency_level() -> str          │  │ + spawn(task, sys, tools)       │
│ + elapsed_seconds (property)          │  │ + spawn_many(tasks, sys)        │
│ + remaining_seconds (property)        │  │ - _compute_subagent_budget()    │
│ + is_expired (property)               │  │ - _spawn_with_budget()          │
└───────────────────────────────────────┘  └─────────────────────────────────┘
```

---

## 2. Sequence Diagram (Turn Execution & Watchdog Interrupt)

This sequence diagram details the life cycle of a session where a timeout occurs. It highlights how the **watchdog thread** and **main runner loop** synchronize via a `threading.Event` and how the API call timeout parameter is bound.

```mermaid
sequenceDiagram
    autonumber
    actor User as Runner Client
    participant Runner as TimedAgentRunner
    participant Watchdog as Watchdog Thread (Daemon)
    participant Injector as TimeInjector
    participant API as Anthropic API Client
    participant Subagent as SubagentRunner

    User->>Runner: run(prompt, tools)
    activate Runner
    Runner->>Runner: Initialize session_start, deadline
    Runner->>Injector: Instantiate (session_start, deadline)
    
    Runner->>Watchdog: Spawn thread & start _watchdog()
    activate Watchdog
    Note over Watchdog: Watchdog sleeps for timeout duration

    rect rgb(240, 245, 255)
        Note over Runner: Loop Turn Start
        Runner->>Injector: wrap_message(content)
        Injector->>Injector: Read wall clock (time.time())
        Injector-->>Runner: status block + content
        
        Runner->>Runner: Compute api_timeout = min(remaining - 5s, 60s)
        Runner->>API: messages.create(timeout=api_timeout)
        activate API
        
        Note over Watchdog: Sleeping...
        Note over Watchdog: Sleep expires (Deadline reached!)
        Watchdog->>Runner: Set _shutdown_event
        deactivate Watchdog
        
        API-->>Runner: Returns assistant response (or times out)
        deactivate API
        
        Runner->>Runner: Check: is _shutdown_event set or time expired?
        Note over Runner: YES! Timeout Detected
    end

    rect rgb(255, 240, 240)
        Note over Runner: Graceful Shutdown Initiated
        Runner->>Runner: Inject <system-reminder> warning
        Runner->>API: messages.create(tools=None, timeout=grace_period)
        activate API
        API-->>Runner: Returns Final Summary response
        deactivate API
        Runner->>Runner: Signal watchdog to stop (set Event)
    end

    Runner-->>User: Return AgentResult(timed_out=True, final_summary)
    deactivate Runner
```

---

## 3. Runner State Machine

The execution state diagram describes the stages of the `TimedAgentRunner` loop and how transition events are handled:

```mermaid
stateDiagram-v2
    [*] --> Initializing : run() called
    Initializing --> NormalTurn : Start watchdog thread
    
    state NormalTurn {
        [*] --> InjectTime : prepends <time-status>
        InjectTime --> CallAPI : invoke messages.create()
        CallAPI --> ParseResponse : response returned
        
        ParseResponse --> EvaluateCompletion : stop_reason == 'end_turn' & no tools
        EvaluateCompletion --> [*] : natural break
        
        ParseResponse --> ToolExecution : stop_reason == 'tool_use'
        ToolExecution --> InjectTime : inject tool results + status block
    }
    
    NormalTurn --> ShutdownPhase : Watchdog Event set / time >= deadline / API timeout
    
    state ShutdownPhase {
        [*] --> StripTools : tools = None
        StripTools --> InjectReminder : append <system-reminder>
        InjectReminder --> FinalAPICall : messages.create(timeout=grace_period)
        FinalAPICall --> CaptureSummary : extract summary text
        CaptureSummary --> [*] : end
        FinalAPICall --> SwallowError : exception thrown
        SwallowError --> [*]
    }
    
    ShutdownPhase --> Completed : Return AgentResult(timed_out=True)
    NormalTurn --> Completed : Return AgentResult(timed_out=False)
    
    Completed --> [*]
```

---

## 4. Multi-Agent Budget Allocation Flow

When an agent decides to run subagents (e.g. to perform research tasks in parallel), the budget propagation logic ensures that the subagents are constrained by the parent's deadline:

```
[ Parent Deadline: T = 120s ]
             │
             ├─► parent_buffer_seconds = 20s (Minimum time needed for parent to summarize)
             ├─► remaining_time = 100s
             │
             ├─► parent_max_fraction = 0.4 (Subagents can consume at most 40% of parent's remaining time)
             ├─► max_allowed_budget = 100s * 0.4 = 40s
             │
             ▼
      [ Total Pool = min(40s, 100s - 20s) = 40s ]
             │
             ├─► Scenario A: Spawn 1 subagent
             │   └─► Budget = 40s
             │
             └─► Scenario B: Spawn 3 concurrent subagents (spawn_many)
                 └─► Equal Budget Division: 40s / 3 = 13.33s per subagent
                     ├─► Subagent 1: timeout = 13.33s
                     ├─► Subagent 2: timeout = 13.33s
                     └─► Subagent 3: timeout = 13.33s
```

---

## 5. Thread Synchronization Details

The harness utilizes standard Python threading synchronization primitives to manage concurrent tasks safely:

1. **`threading.Event`**:
   * **Purpose**: Serves as the shutdown signal between the watchdog thread and the main execution thread.
   * **Watchdog Thread Signaling**: The watchdog sleeps using `self._shutdown_event.wait(timeout=remaining)`. This is highly efficient because if the main thread completes the task early, it calls `self._shutdown_event.set()`, which instantly wakes up the watchdog thread so it can exit immediately rather than hanging around for the rest of the timeout.
2. **`concurrent.futures.ThreadPoolExecutor`**:
   * **Purpose**: Manages concurrent execution of child subagents in `SubagentRunner.spawn_many()`.
   * **Thread Safety**: The subagents are completely independent. Each runs its own instance of `TimedAgentRunner` with its own isolated `_shutdown_event`, own message list, and own watchdog thread. They communicate only by returning their `SubagentResult` to the parent thread when all complete or time out.
