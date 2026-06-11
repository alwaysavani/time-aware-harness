import time
from unittest.mock import patch
import pytest
from harness.time_injector import (
    TimeInjector,
    URGENCY_WINDING_DOWN,
    URGENCY_WRAPPING_UP,
    URGENCY_FINAL_MINUTE
)

def test_time_properties():
    now = time.time()
    session_start = now - 100.0
    deadline = now + 200.0
    
    injector = TimeInjector(session_start, deadline)
    
    # Allow small drift margin
    assert abs(injector.elapsed_seconds - 100.0) < 0.1
    assert abs(injector.remaining_seconds - 200.0) < 0.1
    assert not injector.is_expired

def test_urgency_levels():
    now = time.time()
    session_start = now - 100.0
    
    # 1. Normal (e.g. 10 minutes remaining)
    deadline_normal = now + 600.0
    inj_normal = TimeInjector(session_start, deadline_normal)
    assert inj_normal.get_urgency_level() == "normal"
    
    # 2. Winding down (< 5 minutes remaining, say 4 minutes)
    deadline_wd = now + 240.0
    inj_wd = TimeInjector(session_start, deadline_wd)
    assert inj_wd.get_urgency_level() == "winding_down"
    
    # 3. Wrapping up (< 2 minutes remaining, say 90 seconds)
    deadline_wu = now + 90.0
    inj_wu = TimeInjector(session_start, deadline_wu)
    assert inj_wu.get_urgency_level() == "wrapping_up"
    
    # 4. Final minute (< 1 minute remaining, say 45 seconds)
    deadline_fm = now + 45.0
    inj_fm = TimeInjector(session_start, deadline_fm)
    assert inj_fm.get_urgency_level() == "final_minute"

def test_format_duration():
    injector = TimeInjector(time.time(), time.time() + 100)
    assert injector._format_duration(65) == "1m 5s"
    assert injector._format_duration(120) == "2m 0s"
    assert injector._format_duration(0) == "0m 0s"
    assert injector._format_duration(-10) == "0m 0s"

@patch('time.time')
def test_build_status_block(mock_time):
    mock_time.return_value = 1000.0
    session_start = 1000.0 - 65.0
    deadline = 1000.0 + 305.0 # 5m 5s remaining (normal urgency)
    
    injector = TimeInjector(session_start, deadline)
    status_block = injector.build_status_block()
    
    assert "<time-status>" in status_block
    assert "</time-status>" in status_block
    assert "Session started:" in status_block
    assert "Elapsed: 1m 5s" in status_block
    assert "Remaining: 5m 5s" in status_block
    assert "winding down" not in status_block # Normal urgency should not have flags
    
    # Test wrapping up urgency warning inclusion
    deadline_wu = 1000.0 + 90.0
    injector_wu = TimeInjector(session_start, deadline_wu)
    status_block_wu = injector_wu.build_status_block()
    assert "Remaining: 1m 30s — Start wrapping up and summarizing findings." in status_block_wu

def test_wrap_message():
    session_start = time.time()
    deadline = time.time() + 100
    injector = TimeInjector(session_start, deadline)
    
    wrapped = injector.wrap_message("Test Prompt")
    assert wrapped.endswith("Test Prompt")
    assert "<time-status>" in wrapped
