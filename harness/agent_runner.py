import time
import threading
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple, Callable
import anthropic
from harness.time_injector import TimeInjector

@dataclass
class AgentResult:
    messages: List[Dict[str, Any]]         # Full conversation history
    elapsed_seconds: float                 # Actual wall time used
    timed_out: bool                        # True if stopped by deadline, False if natural completion
    final_summary: Optional[str]           # The graceful shutdown summary, if one was produced
    turn_count: int

class TimedAgentRunner:
    def __init__(
        self,
        timeout_seconds: float,
        grace_period_seconds: float = 30.0,
        max_tokens_per_turn: int = 2048,
        model: str = "claude-sonnet-4-20250514",
        client: Optional[anthropic.Anthropic] = None,
        on_turn: Optional[Callable[[int, str, str, str], None]] = None  # callback(turn_index, status_block, assistant_response, urgency)
    ):
        self.timeout_seconds = timeout_seconds
        self.grace_period_seconds = grace_period_seconds
        self.max_tokens_per_turn = max_tokens_per_turn
        self.model = model
        self.client = client if client is not None else anthropic.Anthropic()
        self.on_turn = on_turn
        
        self._shutdown_event = threading.Event()
        self.time_injector = None
        self.session_start = 0.0
        self.deadline = 0.0

    def _watchdog(self):
        """
        Daemon thread target. Sleeps until deadline, then sets _shutdown_event.
        """
        remaining = self.deadline - time.time()
        # Sleep until deadline, interrupted if shutdown_event is set earlier
        self._shutdown_event.wait(timeout=max(0.0, remaining))
        self._shutdown_event.set()

    def run(
        self,
        system_prompt: str,
        initial_prompt: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_executor: Optional[Callable[[str, Dict[str, Any]], str]] = None  # callback(tool_name, tool_input) -> str
    ) -> AgentResult:
        """
        Runs the timed agent execution loop. Returns when the task finishes naturally,
        is stopped by the watchdog/deadline, or encounters an error.
        """
        self.session_start = time.time()
        self.deadline = self.session_start + self.timeout_seconds
        self.time_injector = TimeInjector(self.session_start, self.deadline)
        self._shutdown_event.clear()

        # Start watchdog thread
        watchdog_thread = threading.Thread(target=self._watchdog, daemon=True)
        watchdog_thread.start()

        messages = []
        turn_count = 0
        timed_out = False
        final_summary = None

        # Build initial prompt with time status prepended
        wrapped_initial = self.time_injector.wrap_message(initial_prompt)
        messages.append({"role": "user", "content": [{"type": "text", "text": wrapped_initial}]})

        try:
            while True:
                # a. Check deadline
                if time.time() >= self.deadline:
                    timed_out = True
                    break

                # b. Check shutdown event
                if self._shutdown_event.is_set():
                    timed_out = True
                    break

                turn_count += 1
                time_remaining = self.deadline - time.time()
                
                # Ensure the timeout passed to Anthropic is safe and at least positive
                api_timeout = max(1.0, min(time_remaining - 5.0, 60.0))

                # c. Make the API Call
                try:
                    # Format tools if present (Anthropic requires non-empty tools list or omit it)
                    api_tools = tools if tools else anthropic.NOT_GIVEN
                    
                    response = self.client.messages.create(
                        model=self.model,
                        max_tokens=self.max_tokens_per_turn,
                        system=system_prompt,
                        messages=messages,
                        tools=api_tools,
                        timeout=api_timeout
                    )
                except (anthropic.APITimeoutError, TimeoutError):
                    # d. Handle API timeout
                    timed_out = True
                    break
                except Exception as e:
                    # Re-raise unexpected API/network errors unless we're shutting down
                    if self._shutdown_event.is_set() or time.time() >= self.deadline:
                        timed_out = True
                        break
                    raise e

                # Check if we timed out during the API call
                if self._shutdown_event.is_set() or time.time() >= self.deadline:
                    timed_out = True
                    break

                # Extract text content from the response
                text_content = ""
                tool_calls = []
                
                # Anthropic content blocks can be text or tool_use
                response_blocks = []
                for block in response.content:
                    if block.type == "text":
                        text_content += block.text
                        response_blocks.append({"type": "text", "text": block.text})
                    elif block.type == "tool_use":
                        tool_calls.append(block)
                        response_blocks.append({
                            "type": "tool_use",
                            "id": block.id,
                            "name": block.name,
                            "input": block.input
                        })

                # Append assistant response to messages
                messages.append({"role": "assistant", "content": response_blocks})

                # Invoke turn callback
                if self.on_turn:
                    self.on_turn(
                        turn_count,
                        self.time_injector.build_status_block(),
                        text_content or "[Tool Use Execution]",
                        self.time_injector.get_urgency_level()
                    )

                # e. Check if natural completion
                # Stop if stop_reason is "end_turn" and there are no tool calls to execute
                if response.stop_reason == "end_turn" and not tool_calls:
                    break

                # If there are tool calls, execute them
                if tool_calls:
                    # Construct tool results message
                    tool_result_content = [
                        {
                            "type": "text",
                            "text": self.time_injector.build_status_block()
                        }
                    ]
                    
                    for tool_call in tool_calls:
                        if tool_executor:
                            try:
                                result_str = tool_executor(tool_call.name, tool_call.input)
                            except Exception as ex:
                                result_str = f"Error executing tool: {str(ex)}"
                        else:
                            result_str = f"Error: No tool executor registered for tool '{tool_call.name}'"
                        
                        tool_result_content.append({
                            "type": "tool_result",
                            "tool_use_id": tool_call.id,
                            "content": result_str
                        })
                        
                    messages.append({"role": "user", "content": tool_result_content})
                else:
                    # No tool calls but stop_reason was not "end_turn" (e.g. max_tokens or continue)
                    wrapped_continue = self.time_injector.wrap_message("[Continue]")
                    messages.append({"role": "user", "content": [{"type": "text", "text": wrapped_continue}]})

        finally:
            # Signal watchdog to stop
            self._shutdown_event.set()

        # Handle graceful shutdown if we timed out
        if timed_out:
            messages, final_summary = self._graceful_shutdown(messages, system_prompt)

        actual_elapsed = time.time() - self.session_start
        return AgentResult(
            messages=messages,
            elapsed_seconds=actual_elapsed,
            timed_out=timed_out,
            final_summary=final_summary,
            turn_count=turn_count
        )

    def _graceful_shutdown(self, messages: List[Dict[str, Any]], system_prompt: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """
        Executes the final turn for a graceful shutdown. Sends the system reminder,
        makes a final API call without tools, and captures the summary.
        """
        elapsed_formatted = self.time_injector._format_duration(self.time_injector.elapsed_seconds)
        
        shutdown_text = (
            "<system-reminder>\n"
            f"TIME LIMIT REACHED. You have used {elapsed_formatted}.\n\n"
            "STOP all current work immediately. Do not start any new searches,\n"
            "file reads, or tool calls.\n\n"
            "Provide a final summary of:\n"
            "1. What you accomplished\n"
            "2. What you found\n"
            "3. What remains incomplete\n\n"
            "Keep your summary under 300 words.\n"
            "</system-reminder>"
        )

        messages.append({"role": "user", "content": [{"type": "text", "text": shutdown_text}]})
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens_per_turn,
                system=system_prompt,
                messages=messages,
                tools=anthropic.NOT_GIVEN,  # Strictly NO tools allowed in shutdown
                timeout=self.grace_period_seconds
            )
            
            # Extract text from final response
            final_summary = ""
            response_blocks = []
            for block in response.content:
                if block.type == "text":
                    final_summary += block.text
                    response_blocks.append({"type": "text", "text": block.text})
            
            messages.append({"role": "assistant", "content": response_blocks})
            return messages, final_summary.strip()
            
        except Exception:
            # Swallow any network errors, timeouts during shutdown and return current history
            return messages, None
