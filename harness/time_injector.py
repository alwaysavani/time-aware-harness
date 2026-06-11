import time

# Urgency thresholds in seconds
URGENCY_WINDING_DOWN = 300.0  # < 5 minutes
URGENCY_WRAPPING_UP = 120.0   # < 2 minutes
URGENCY_FINAL_MINUTE = 60.0   # < 1 minute

class TimeInjector:
    """
    Semantic Layer: Prepends a <time-status> block to prompt messages.
    Ensures the model is aware of the exact elapsed and remaining time,
    as well as time-based urgency flags.
    """
    def __init__(self, session_start: float, deadline: float):
        self._session_start = session_start
        self._deadline = deadline

    @property
    def elapsed_seconds(self) -> float:
        """Returns the actual elapsed time in seconds since the start of the session."""
        return max(0.0, time.time() - self._session_start)

    @property
    def remaining_seconds(self) -> float:
        """Returns the remaining time in seconds until the deadline."""
        return self._deadline - time.time()

    @property
    def is_expired(self) -> bool:
        """Returns True if the current time has passed the deadline."""
        return time.time() >= self._deadline

    def get_urgency_level(self) -> str:
        """
        Returns one of: "normal" | "winding_down" | "wrapping_up" | "final_minute"
        Based on remaining time thresholds.
        """
        rem = self.remaining_seconds
        if rem < URGENCY_FINAL_MINUTE:
            return "final_minute"
        elif rem < URGENCY_WRAPPING_UP:
            return "wrapping_up"
        elif rem < URGENCY_WINDING_DOWN:
            return "winding_down"
        else:
            return "normal"

    def _format_duration(self, seconds: float) -> str:
        """Formats a duration in seconds into 'Xm Ys' representation."""
        seconds = max(0.0, seconds)
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins}m {secs}s"

    def build_status_block(self) -> str:
        """
        Returns the <time-status> XML block with current elapsed, remaining,
        and urgency warnings. Always reads the wall clock live.
        """
        # Session start format
        start_time_str = time.strftime('%H:%M:%S', time.localtime(self._session_start))
        
        # Live calculation
        elapsed_str = self._format_duration(self.elapsed_seconds)
        rem_seconds = self.remaining_seconds
        rem_str = self._format_duration(rem_seconds)
        
        # Determine urgency suffix
        urgency = self.get_urgency_level()
        suffix = ""
        if urgency == "winding_down":
            suffix = " — Begin winding down new sub-tasks."
        elif urgency == "wrapping_up":
            suffix = " — Start wrapping up and summarizing findings."
        elif urgency == "final_minute":
            suffix = " ⚠️ FINAL MINUTE — wrap up now."
            
        return (
            "<time-status>\n"
            f"Session started: {start_time_str}\n"
            f"Elapsed: {elapsed_str}\n"
            f"Remaining: {rem_str}{suffix}\n"
            "</time-status>"
        )

    def wrap_message(self, content: str) -> str:
        """Prepends the live status block to the message content."""
        status_block = self.build_status_block()
        return f"{status_block}\n\n{content}"
