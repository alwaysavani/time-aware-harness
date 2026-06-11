SCENARIOS = {
    "quick": (
        "Summarize what transformers are. Stop after 2 minutes.",
        120.0
    ),
    "medium": (
        "Research recent advances in RAG systems. Stop after 5 minutes.",
        300.0
    ),
    "subagent": (
        "Research diffusion models and their applications. Use subagents for parallelism. Stop after 8 minutes.",
        480.0
    ),
    "natural": (
        "Quick overview of vector databases, half an hour max.",
        None  # Timeout to be extracted from prompt dynamically
    ),
}
