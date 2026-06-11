import os
import sys
import time
import argparse
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.live import Live

# Ensure the parent directory is in path to import harness
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harness import TimedAgentRunner, SubagentRunner, parse_timeout
from demo.scenarios import SCENARIOS

console = Console()

# --- Mock Anthropic Client implementation for demonstration ---

class MockContentBlock:
    def __init__(self, type_str, text="", id_str=None, name=None, input_dict=None):
        self.type = type_str
        self.text = text
        self.id = id_str
        self.name = name
        self.input = input_dict

class MockMessageResponse:
    def __init__(self, content, stop_reason="end_turn"):
        self.content = content
        self.stop_reason = stop_reason

class MockMessages:
    def __init__(self, run_delay: float):
        self.run_delay = run_delay

    def create(self, model, max_tokens, system, messages, tools=None, timeout=None):
        # Simulate processing time
        time.sleep(self.run_delay)

        # Get last user message content
        last_message = messages[-1]
        last_content = last_message["content"]
        last_text = ""
        if isinstance(last_content, str):
            last_text = last_content
        elif isinstance(last_content, list):
            last_text = "".join([
                b.get("text", "") for b in last_content 
                if isinstance(b, dict) and b.get("type") == "text"
            ])

        # Graceful shutdown detection
        if "<system-reminder>" in last_text:
            return MockMessageResponse(
                content=[MockContentBlock(
                    "text",
                    text=(
                        "### Final Summary (Graceful Shutdown)\n\n"
                        "1. **Accomplished**: Gathered core architectural notes on the topic.\n"
                        "2. **Found**: Budgeting subagent execution prevents child agent runaway loops.\n"
                        "3. **Incomplete**: Full comparative matrix of performance under stress conditions."
                    )
                )],
                stop_reason="end_turn"
            )

        # Subagent spawning scenario simulation
        user_prompt = messages[0]["content"]
        if isinstance(user_prompt, list):
            user_prompt = user_prompt[0].get("text", "")
            
        is_subagent_task = "subagent" in user_prompt.lower()
        turn_count = len([m for m in messages if m["role"] == "user"])

        if is_subagent_task and turn_count == 1 and tools != None and tools != "not_given":
            return MockMessageResponse(
                content=[
                    MockContentBlock("text", text="I will launch two concurrent researchers to investigate this topic in parallel."),
                    MockContentBlock(
                        "tool_use",
                        id_str="tool_mock_1",
                        name="spawn_researchers",
                        input_dict={"tasks": ["Research part A", "Research part B"]}
                    )
                ],
                stop_reason="tool_use"
            )

        # Normal answers
        responses = [
            "Here is the initial summary of the requested topic. Attention mechanisms allow sequence-to-sequence mappings without recurrence.",
            "Adding more details, Multi-Head Attention projects queries, keys, and values into multiple representation subspaces.",
            "We are finalising the evaluation. The feed-forward network consists of two linear transformations with a ReLU activation.",
            "Completed the requested overview. Ready for further tasks."
        ]
        idx = min(turn_count - 1, len(responses) - 1)
        stop_reason = "max_tokens" if idx < len(responses) - 1 else "end_turn"
        return MockMessageResponse(
            content=[MockContentBlock("text", text=responses[idx])],
            stop_reason=stop_reason
        )

class MockAnthropicClient:
    def __init__(self, run_delay: float = 1.0):
        self.messages = MockMessages(run_delay)

# --- End of Mock Client ---

def format_time(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins}m {secs}s"

def main():
    parser = argparse.ArgumentParser(description="Timed Agent Harness Demo")
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()),
        help="Run a pre-built scenario"
    )
    parser.add_argument(
        "--prompt",
        help="Custom initial prompt"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        help="Timeout in seconds (overrides parsed/scenario timeout)"
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=False,
        help="Run in mock mode using simulated responses (highly recommended for testing timeouts)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Output full model responses instead of truncating"
    )
    args = parser.parse_args()

    console.print(Panel.fit("[bold cyan]⏱ Timed Agent Harness Demo[/bold cyan]", border_style="cyan"))

    # Determine prompt and timeout
    prompt = ""
    timeout = None

    if args.scenario:
        scenario_prompt, scenario_timeout = SCENARIOS[args.scenario]
        prompt = scenario_prompt
        timeout = scenario_timeout
        console.print(f"[bold green]Running pre-built scenario:[/bold green] '{args.scenario}'")
        console.print(f"Prompt: \"{prompt}\"")
    elif args.prompt:
        prompt = args.prompt
        console.print(f"[bold green]Running custom prompt:[/bold green] \"{prompt}\"")
    else:
        # Default fallback
        prompt = "Research diffusion models. Stop after 5 minutes."
        timeout = 300.0
        console.print(f"[bold yellow]No prompt specified. Using default:[/bold yellow] \"{prompt}\"")

    # Natural Language Timeout Parsing
    parsed_timeout = parse_timeout(prompt)
    if parsed_timeout is not None:
        console.print(f"✓ [bold green]Time constraint detected:[/bold green] {format_time(parsed_timeout)}")
        if timeout is None:
            timeout = parsed_timeout
    else:
        console.print("ℹ [bold yellow]No natural language time constraint found in prompt.[/bold yellow]")

    # Override if requested
    if args.timeout is not None:
        timeout = args.timeout
        console.print(f"[bold yellow]Timeout overridden by CLI arg:[/bold yellow] {format_time(timeout)}")

    if timeout is None:
        # Fallback default if not specified anywhere
        timeout = 10.0 if args.mock else 300.0
        console.print(f"[bold yellow]No timeout specified. Defaulting to:[/bold yellow] {format_time(timeout)}")

    console.print(f"Watchdog Timeout: [bold cyan]{format_time(timeout)}[/bold cyan]")
    
    # Initialize client
    client = None
    if args.mock:
        console.print("[bold yellow]Mock mode activated — simulating Anthropic API turns.[/bold yellow]")
        # In mock mode, if timeout is very short, make turn delay proportional so the watchdog triggers
        delay = 1.5 if timeout <= 10.0 else 0.5
        client = MockAnthropicClient(run_delay=delay)
    else:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            console.print("[bold red]Error: ANTHROPIC_API_KEY environment variable not set.[/bold red]")
            console.print("Please set it in your environment or run with --mock flag.")
            sys.exit(1)
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)

    # Tool executor implementation
    def tool_executor(name: str, tool_input: dict) -> str:
        if name == "spawn_researchers":
            tasks = tool_input.get("tasks", [])
            console.print(f"\n[bold magenta]── Spawning Subagents ──[/bold magenta]")
            console.print(f"Tasks: {tasks}")
            
            # Subagent runner gets parent's deadline
            parent_runner = getattr(runner, "deadline", time.time() + timeout)
            
            # In mock mode, we use parent buffer of 2 seconds for quick timeout demonstration
            buffer_sec = 2.0 if args.mock else 30.0
            
            sub_runner = SubagentRunner(
                parent_deadline=runner.deadline,
                parent_buffer_seconds=buffer_sec,
                client=client,
                max_budget_fraction=0.4
            )
            
            sub_results = sub_runner.spawn_many(tasks)
            
            results_summary = []
            for i, res in enumerate(sub_results):
                console.print(f"[bold magenta]Subagent {i+1} completed:[/bold magenta] '{res.task}'")
                console.print(f"  Budget: {res.budget_seconds:.1f}s | Elapsed: {res.elapsed_seconds:.1f}s | Timed out: {res.timed_out}")
                console.print(f"  Output: {res.output[:80]}...")
                results_summary.append(f"Task '{res.task}': {res.output}")
                
            return "\n".join(results_summary)
        return f"Unknown tool: {name}"

    # Turn Callback to display what the model sees
    def on_turn_callback(turn_index: int, status_block: str, response: str, urgency: str):
        console.print(f"\n[bold green]── Turn {turn_index} ──[/bold green]")
        
        # Display the status block injected
        console.print(Panel(
            Text(status_block, style="dim"),
            title="Injected Time Status Block",
            border_style="yellow"
        ))
        
        # Display response
        display_resp = response
        if not args.verbose and len(response) > 200:
            display_resp = response[:200] + "... [bold cyan](truncated, use --verbose to show full)[/bold cyan]"
            
        console.print(Panel(
            display_resp,
            title="Assistant Response",
            border_style="blue"
        ))
        
        # Display Urgency Level
        urg_style = "green"
        if urgency == "winding_down":
            urg_style = "yellow"
        elif urgency in ("wrapping_up", "final_minute"):
            urg_style = "red bold"
        console.print(f"Urgency Level: [bold {urg_style}]{urgency}[/bold {urg_style}]")

    # Define tools list if subagent scenario is chosen
    tools = None
    if "subagent" in args.scenario if args.scenario else "subagents" in prompt.lower():
        tools = [{
            "name": "spawn_researchers",
            "description": "Spawn multiple subagents in parallel to research specific sub-topics.",
            "input_schema": {
                "type": "OBJECT",
                "properties": {
                    "tasks": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"},
                        "description": "The list of research tasks for subagents."
                    }
                },
                "required": ["tasks"]
            }
        }]

    # Create and run the timed agent
    runner = TimedAgentRunner(
        timeout_seconds=timeout,
        grace_period_seconds=3.0 if args.mock else 30.0, # short grace period for mock
        client=client,
        on_turn=on_turn_callback
    )

    console.print("\n[bold green]Starting Timed Agent Execution Loop...[/bold green]\n")
    
    agent_result = runner.run(
        system_prompt="You are a helpful researcher who adheres strictly to time constraints.",
        initial_prompt=prompt,
        tools=tools,
        tool_executor=tool_executor
    )

    # Output final summary or completion details
    console.print("\n" + "="*50 + "\n")
    if agent_result.timed_out:
        console.print("[bold red]⏱ TIME LIMIT REACHED — graceful shutdown initiated[/bold red]")
        if agent_result.final_summary:
            console.print(Panel(
                agent_result.final_summary,
                title="Graceful Shutdown Summary",
                border_style="red"
            ))
        else:
            console.print("[bold red]No graceful summary was produced due to timeout/error in shutdown turn.[/bold red]")
    else:
        console.print("[bold green]✓ Agent completed task naturally before deadline.[/bold green]")

    # Session Report
    table = Table(title="Session Report", border_style="cyan")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", style="magenta")
    
    table.add_row("Total Turns", str(agent_result.turn_count))
    table.add_row("Elapsed Time", f"{agent_result.elapsed_seconds:.2f} seconds ({format_time(agent_result.elapsed_seconds)})")
    table.add_row("Timeout Enforced", "Yes" if agent_result.timed_out else "No")
    table.add_row("Final Message Summary Captured", "Yes" if agent_result.final_summary else "No")
    
    console.print(table)

if __name__ == "__main__":
    main()
