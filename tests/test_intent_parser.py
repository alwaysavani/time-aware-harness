import datetime
from unittest.mock import patch, MagicMock
from harness.intent_parser import parse_timeout, _parse_regex

def test_regex_durations():
    # Direct stop after
    assert _parse_regex("stop after 10 minutes") == 600.0
    assert _parse_regex("max 5 mins") == 300.0
    assert _parse_regex("within 2 hrs") == 7200.0
    
    # You have / budget of
    assert _parse_regex("you have 1 hour") == 3600.0
    assert _parse_regex("budget of 15 seconds") == 15.0
    
    # Special phrases
    assert _parse_regex("you have half an hour") == 1800.0
    assert _parse_regex("half hour max") == 1800.0
    
    # Inline modifiers
    assert _parse_regex("run a 5-minute search") == 300.0
    assert _parse_regex("1.5-hour task") == 5400.0
    
    # General fallback
    assert _parse_regex("Summarize vector databases in 1.5 hours") == 5400.0
    assert _parse_regex("take 45 secs") == 45.0

def test_regex_ranges():
    # Ranges take the upper bound
    assert _parse_regex("stop after 5 to 10 minutes") == 600.0
    assert _parse_regex("between 1 and 2 hours") == 7200.0
    assert _parse_regex("run for 10-15 mins") == 900.0

class MockDatetime(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime.datetime(2026, 6, 11, 14, 0, 0)

@patch('harness.intent_parser.datetime.datetime', MockDatetime)
def test_regex_clock_targets():
    # 1. Target in the future, same day (15:00) -> 1 hour = 3600s
    assert _parse_regex("finish by 15:00") == 3600.0
    assert _parse_regex("finish by 3:00 pm") == 3600.0
    
    # 2. Target in the future, PM guess (15:30) -> 1.5 hours = 5400s
    assert _parse_regex("before 3:30") == 5400.0
    
    # 3. Target in the past today, assumed tomorrow (13:00) -> 23 hours = 82800s
    assert _parse_regex("by 1:00 pm") == 82800.0

@patch('harness.intent_parser.anthropic.Anthropic')
@patch.dict('os.environ', {'ANTHROPIC_API_KEY': 'fake_key'})
def test_model_fallback(mock_anthropic_class):
    # Setup mock Anthropic client
    mock_client = MagicMock()
    mock_anthropic_class.return_value = mock_client
    
    mock_response = MagicMock()
    mock_block = MagicMock()
    mock_block.type = "text"
    mock_block.text = '{"seconds": 120.0}'
    mock_response.content = [mock_block]
    mock_client.messages.create.return_value = mock_response
    
    # This should trigger model fallback if regex fails
    res = parse_timeout("do a complicated task under some time frame")
    
    assert res == 120.0
    mock_client.messages.create.assert_called_once()
