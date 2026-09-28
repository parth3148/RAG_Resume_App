class LLMService:
    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model_name = model_name

    def generate(self, prompt: str) -> str:
        return f"Using model {self.model_name}, I found relevant resume details for: {prompt}"
