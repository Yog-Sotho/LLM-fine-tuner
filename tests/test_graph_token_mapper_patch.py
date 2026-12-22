import importlib.util
from pathlib import Path

module_path = Path(__file__).parents[1] / "data" / "graph_token_mapper.py"
spec = importlib.util.spec_from_file_location("graph_token_mapper_patch", module_path)
assert spec is not None and spec.loader is not None
graph_mapper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(graph_mapper)

GRAPH_TOKENS = graph_mapper.GRAPH_TOKENS
GraphTokenMapper = graph_mapper.GraphTokenMapper


class StubTokenizer:
    def __init__(self):
        self.added = []
        self.replace_existing = None

    def add_special_tokens(self, payload, *, replace_additional_special_tokens=True):
        self.added.extend(payload["additional_special_tokens"])
        self.replace_existing = replace_additional_special_tokens
        return len(payload["additional_special_tokens"])

    def __call__(self, text, **kwargs):
        return {"text": text, "kwargs": kwargs}

    def encode(self, text, **kwargs):
        return (text, kwargs)

    def __len__(self):
        return 12


def test_mapper_adds_markers_and_delegates_to_tokenizer():
    tokenizer = StubTokenizer()
    mapper = GraphTokenMapper(tokenizer)
    cfg = {
        "nodes": [
            {"id": "b0", "code": "if ready:", "start_line": 1},
            {"id": "b1", "kind": "basic_block", "start_line": 2},
        ],
        "edges": [{
            "source": "b0",
            "target": "b1",
            "edge_type": "conditional",
            "condition": "ready",
        }],
    }

    rendered = mapper.render(cfg)
    result = mapper(cfg, truncation=True)

    assert tuple(tokenizer.added) == GRAPH_TOKENS
    assert tokenizer.replace_existing is False
    assert "[EDGE_COND]\nready\n[JUMP_TARGET]\nb1" in rendered
    assert result["text"] == rendered
    assert result["kwargs"] == {"truncation": True}
    assert len(mapper) == len(tokenizer) == 12
