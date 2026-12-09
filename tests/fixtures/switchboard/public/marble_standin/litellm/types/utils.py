class Message:
    def __init__(self, role="assistant", content=None, tool_calls=None, **extra):
        self.role, self.content, self.tool_calls = role, content, tool_calls
