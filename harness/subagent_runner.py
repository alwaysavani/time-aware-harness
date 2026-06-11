import time
import concurrent.futures
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import anthropic
from harness.agent_runner import TimedAgentRunner

@dataclass
class SubagentResult:
    task: str
    output: str                  # Final assistant message from the subagent
    timed_out: bool
    elapsed_seconds: float
    budget_seconds: float        # How much time the subagent was given

class SubagentRunner:
    def __init__(
        self,
        parent_deadline: float,
        max_budget_fraction: float = 0.4,
        parent_buffer_seconds: float = 30.0,
        max_concurrent: int = 4,
        client: Optional[anthropic.Anthropic] = None,
        model: str = "claude-sonnet-4-20250514",
        grace_period_seconds: float = 30.0,
        max_tokens_per_turn: int = 2048
    ):
        self.parent_deadline = parent_deadline
        self.max_budget_fraction = max_budget_fraction
        self.parent_buffer_seconds = parent_buffer_seconds
        self.max_concurrent = max_concurrent
        self.client = client
        self.model = model
        self.grace_period_seconds = grace_period_seconds
        self.max_tokens_per_turn = max_tokens_per_turn

    def _compute_subagent_budget(self, num_subagents: int = 1) -> Optional[float]:
        """
        Calculates the time budget for one or more subagents.
        If parent's remaining time is less than the buffer, returns None.
        Otherwise, calculates max fraction and splits it equally among subagents.
        """
        now = time.time()
        parent_remaining = self.parent_deadline - now

        if parent_remaining <= self.parent_buffer_seconds:
            return None

        # Max budget that can be spent on this subagent batch
        max_allowed = parent_remaining * self.max_budget_fraction
        total_budget = min(max_allowed, parent_remaining - self.parent_buffer_seconds)
        
        # Divide budget equally
        budget_per_subagent = total_budget / num_subagents
        if budget_per_subagent <= 0.0:
            return None
            
        return budget_per_subagent

    def _spawn_with_budget(
        self,
        task: str,
        budget: Optional[float],
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> SubagentResult:
        """Helper to run a subagent with a pre-calculated budget."""
        if budget is None:
            return SubagentResult(
                task=task,
                output="[SKIPPED: insufficient time remaining]",
                timed_out=False,
                elapsed_seconds=0.0,
                budget_seconds=0.0
            )

        runner = TimedAgentRunner(
            timeout_seconds=budget,
            grace_period_seconds=self.grace_period_seconds,
            max_tokens_per_turn=self.max_tokens_per_turn,
            model=self.model,
            client=self.client
        )

        sys_prompt = system_prompt or "You are a helpful subagent assistant."
        result = runner.run(system_prompt=sys_prompt, initial_prompt=task, tools=tools)

        # Extract output (the last assistant text message in result.messages)
        output = ""
        for msg in reversed(result.messages):
            if msg.get("role") == "assistant":
                content = msg.get("content", [])
                if isinstance(content, str):
                    output = content
                elif isinstance(content, list):
                    output = "".join([
                        b.get("text", "") for b in content 
                        if isinstance(b, dict) and b.get("type") == "text"
                    ])
                break

        return SubagentResult(
            task=task,
            output=output or "[No output produced]",
            timed_out=result.timed_out,
            elapsed_seconds=result.elapsed_seconds,
            budget_seconds=budget
        )

    def spawn(
        self,
        task: str,
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> SubagentResult:
        """
        Synchronous. Spawns a single child agent.
        Blocks until the subagent completes or its budget expires.
        """
        budget = self._compute_subagent_budget(num_subagents=1)
        return self._spawn_with_budget(task, budget, system_prompt, tools)

    def spawn_many(
        self,
        tasks: List[str],
        system_prompt: Optional[str] = None
    ) -> List[SubagentResult]:
        """
        Runs multiple subagents concurrently using a thread pool.
        All subagents share equal budget slices and must complete before parent deadline.
        """
        if not tasks:
            return []

        budget = self._compute_subagent_budget(num_subagents=len(tasks))

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_concurrent) as executor:
            futures = [
                executor.submit(self._spawn_with_budget, task, budget, system_prompt)
                for task in tasks
            ]
            return [f.result() for f in futures]
