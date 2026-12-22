"""Well-known models to offer for download.

Ollama has no API that lists its library, so this list is kept by hand. Names and
sizes come from the manifests on registry.ollama.ai (checked 2026-12-22).
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Suggestion:
    """A model that can be downloaded."""

    name: str  # always with a tag, the way Ollama lists installed models
    size: int
    about: str


CATALOGUE = (
    Suggestion("qwen3:0.6b", 522_653_767, "Chat, tiny"),
    Suggestion("qwen3:1.7b", 1_359_293_444, "Chat, small"),
    Suggestion("qwen3:4b", 2_497_293_931, "Chat"),
    Suggestion("qwen3:8b", 5_225_388_164, "Chat"),
    Suggestion("qwen3:14b", 9_276_198_565, "Chat"),
    Suggestion("qwen3.5:4b", 3_324_173_934, "Chat and images"),
    Suggestion("qwen3.5:9b", 6_550_825_550, "Chat and images"),
    Suggestion("gemma3:1b", 806_067_407, "Chat, tiny"),
    Suggestion("gemma3:4b", 3_350_272_403, "Chat and images"),
    Suggestion("gemma3:12b", 8_164_039_732, "Chat and images"),
    Suggestion("gemma4:e2b", 4_587_156_505, "Chat, images and audio"),
    Suggestion("gemma4:e4b", 6_583_656_505, "Chat, images and audio"),
    Suggestion("llama3.2:3b", 2_019_393_189, "Chat, small"),
    Suggestion("llama3.1:8b", 4_920_753_328, "Chat"),
    Suggestion("mistral:7b", 4_372_824_384, "Chat"),
    Suggestion("ministral-3:8b", 6_022_236_616, "Chat and images"),
    Suggestion("phi4-mini:3.8b", 2_491_876_774, "Chat, small"),
    Suggestion("phi4:14b", 9_053_116_391, "Chat"),
    Suggestion("deepseek-r1:8b", 5_225_376_047, "Reasoning"),
    Suggestion("gpt-oss:20b", 13_793_441_566, "Reasoning, large"),
    Suggestion("qwen2.5-coder:1.5b-base", 986_060_385, "Code autocomplete"),
    Suggestion("qwen2.5-coder:3b-base", 1_929_910_826, "Code autocomplete"),
    Suggestion("qwen2.5-coder:7b", 4_683_087_561, "Coding"),
    Suggestion("qwen3-coder:30b", 18_556_700_761, "Coding, large"),
    Suggestion("devstral:24b", 14_333_928_046, "Coding, large"),
    Suggestion("embeddinggemma:latest", 621_875_917, "Embeddings"),
    Suggestion("nomic-embed-text:latest", 274_302_450, "Embeddings"),
    Suggestion("bge-m3:latest", 1_157_672_605, "Embeddings"),
)
