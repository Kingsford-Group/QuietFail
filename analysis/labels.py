"""Display names for the agents, as the paper prints them."""

DISPLAY = {"llama-8b": "Llama-3.1-8B", "llama-70b": "Llama-3.1-70B",
           "deepseek-v4": "DeepSeek-V4", "claude-haiku": "Claude Haiku 4.5",
           "gpt-4.1": "GPT-4.1", "gpt-4.1-mini": "GPT-4.1-mini",
           "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite", "sonnet5": "Claude Sonnet 5"}
SHORT = {"llama-8b": "L-8B", "llama-70b": "L-70B", "deepseek-v4": "DS-V4",
         "claude-haiku": "Haiku", "gpt-4.1": "GPT4.1", "gpt-4.1-mini": "GPT4.1m",
         "gemini-3.1-flash-lite": "G3.1FL"}


def disp(m):
    return DISPLAY.get(m, m)


def short(m):
    return SHORT.get(m, m)
