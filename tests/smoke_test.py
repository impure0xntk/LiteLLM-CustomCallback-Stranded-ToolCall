import sys

sys.path.insert(0, 'callbacks')

import stranded_tool_calls
print('Import OK')

callback = stranded_tool_calls.StrandedToolCallsCallback()
print('Instantiation OK')

# Quick smoke test
class MockChoice:
    def __init__(self, finish_reason, message):
        self.finish_reason = finish_reason
        self.message = message
class MockMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls
class MockResponse:
    def __init__(self, choices):
        self.choices = choices

# Stranded case
r = MockResponse([MockChoice('tool_calls', MockMessage(content='', tool_calls=[]))])
assert callback._is_stranded_tool_calls(r) == True

# Normal case
r = MockResponse([MockChoice('stop', MockMessage(content='hello', tool_calls=None))])
assert callback._is_stranded_tool_calls(r) == False

print('Smoke tests passed')
