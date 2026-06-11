import time
import pytest
from unittest.mock import MagicMock, patch
from harness.agent_runner import TimedAgentRunner, AgentResult
from harness.subagent_runner import SubagentRunner, SubagentResult

# Create mock classes to simulate Anthropic's message responses
class MockBlock:
    def __init__(self, type_str, text):
        self.type = type_str
        self.text = text

class MockMessage:
    def __init__(self, text, stop_reason="end_turn"):
        self.content = [MockBlock("text", text)]
        self.stop_reason = stop_reason

def test_natural_completion():
    mock_client = MagicMock()
    mock_client.messages.create.return_value = MockMessage("Final answer.", stop_reason="end_turn")
    
    runner = TimedAgentRunner(
        timeout_seconds=10.0,
        grace_period_seconds=2.0,
        client=mock_client
    )
    
    result = runner.run(
        system_prompt="system",
        initial_prompt="hello"
    )
    
    assert not result.timed_out
    assert result.turn_count == 1
    assert len(result.messages) == 2 # 1 User, 1 Assistant
    assert result.final_summary is None

def test_watchdog_timeout_enforcement():
    mock_client = MagicMock()
    
    # We want to simulate a slow first turn that times out.
    # The client create call will block for 0.3s.
    # We set the runner timeout to 0.1s.
    # The watchdog thread will fire after 0.1s and set the shutdown event.
    # When the runner wakes up, it detects the timeout and triggers graceful shutdown.
    def slow_create(*args, **kwargs):
        # Sleep to exceed the 0.1s timeout
        time.sleep(0.3)
        return MockMessage("This should not be returned normally", stop_reason="end_turn")
        
    mock_client.messages.create.side_effect = slow_create
    
    # Setup final summary mock for the shutdown call
    # Note: after timeout, the runner calls create one more time for graceful shutdown.
    # We want the second call (for shutdown) to return the summary response.
    shutdown_response = MockMessage("Here is the shutdown summary.", stop_reason="end_turn")
    
    call_count = 0
    def side_effect_func(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        # The second call is the graceful shutdown turn
        if call_count > 1:
            return shutdown_response
        time.sleep(0.3)
        return MockMessage("Slow normal message", stop_reason="end_turn")
        
    mock_client.messages.create.side_effect = side_effect_func

    runner = TimedAgentRunner(
        timeout_seconds=0.1,  # Ultra short timeout to force watchdog trigger
        grace_period_seconds=0.5,
        client=mock_client
    )
    
    result = runner.run(
        system_prompt="system",
        initial_prompt="hello"
    )
    
    assert result.timed_out
    assert result.final_summary == "Here is the shutdown summary."
    # The messages should contain the initial user prompt, the shutdown reminder user prompt, and the final assistant summary
    assert len(result.messages) == 3 
    assert "<system-reminder>" in result.messages[1]["content"][0]["text"]

def test_subagent_budget_calculation():
    now = time.time()
    parent_deadline = now + 100.0 # 100s remaining
    
    # Max budget fraction = 0.4 -> 40s
    # Buffer = 20s
    # Max allowed is min(40, 100 - 20) = 40s
    runner = SubagentRunner(
        parent_deadline=parent_deadline,
        max_budget_fraction=0.4,
        parent_buffer_seconds=20.0
    )
    
    # Single subagent budget
    budget = runner._compute_subagent_budget(num_subagents=1)
    assert abs(budget - 40.0) < 0.1
    
    # Multiple subagents budget (should divide equally)
    budget_multiple = runner._compute_subagent_budget(num_subagents=4)
    assert abs(budget_multiple - 10.0) < 0.1

def test_subagent_insufficient_time():
    now = time.time()
    parent_deadline = now + 15.0 # Remaining time is 15s
    
    # Buffer = 20s. Since 15 < 20, it should not spawn subagents.
    runner = SubagentRunner(
        parent_deadline=parent_deadline,
        max_budget_fraction=0.4,
        parent_buffer_seconds=20.0
    )
    
    res = runner.spawn("task info")
    assert res.output == "[SKIPPED: insufficient time remaining]"
    assert res.budget_seconds == 0.0
    assert not res.timed_out

def test_subagent_runner_spawn():
    mock_client = MagicMock()
    mock_client.messages.create.return_value = MockMessage("Subagent completed task.", stop_reason="end_turn")
    
    now = time.time()
    runner = SubagentRunner(
        parent_deadline=now + 100.0,
        max_budget_fraction=0.5,
        parent_buffer_seconds=10.0,
        client=mock_client
    )
    
    res = runner.spawn("research topic X")
    
    assert res.task == "research topic X"
    assert res.output == "Subagent completed task."
    assert abs(res.budget_seconds - 50.0) < 0.2
    assert not res.timed_out
    assert res.elapsed_seconds > 0.0

def test_subagent_runner_spawn_many():
    mock_client = MagicMock()
    mock_client.messages.create.return_value = MockMessage("Task done.", stop_reason="end_turn")
    
    now = time.time()
    runner = SubagentRunner(
        parent_deadline=now + 100.0,
        max_budget_fraction=0.5,
        parent_buffer_seconds=10.0,
        client=mock_client,
        max_concurrent=3
    )
    
    tasks = ["task A", "task B", "task C"]
    results = runner.spawn_many(tasks)
    
    assert len(results) == 3
    for res in results:
        assert res.output == "Task done."
        # Budget = 50.0 / 3 = 16.67
        assert abs(res.budget_seconds - 16.67) < 0.2
