"""Render CFG metadata as text while leaving tokenization to Hugging Face."""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

GRAPH_TOKENS = (
    "[BLOCK_START]",
    "[BLOCK_END]",
    "[EDGE_COND]",
    "[EDGE_UNCOND]",
    "[JUMP_TARGET]",
)


class GraphTokenMapper:
    """Add CFG markers, then delegate encoding to the supplied tokenizer."""

    def __init__(self, tokenizer: Any, *, register_special_tokens: bool = True) -> None:
        self.tokenizer = tokenizer
        self.added_tokens = 0
        if register_special_tokens:
            self.added_tokens = tokenizer.add_special_tokens(
                {"additional_special_tokens": list(GRAPH_TOKENS)},
                replace_additional_special_tokens=False,
            )

    @staticmethod
    def _load_cfg(cfg: Mapping[str, Any] | str) -> Mapping[str, Any]:
        if isinstance(cfg, str):
            cfg = json.loads(cfg)
        if not isinstance(cfg, Mapping):
            raise TypeError("CFG must be a mapping or a JSON object string.")
        if not isinstance(cfg.get("nodes"), list) or not isinstance(cfg.get("edges"), list):
            raise ValueError("CFG JSON must contain 'nodes' and 'edges' arrays.")
        return cfg

    def render(self, cfg: Mapping[str, Any] | str) -> str:
        """Flatten blocks and outgoing edges into an ordered, readable stream."""
        cfg = self._load_cfg(cfg)
        nodes = cfg["nodes"]
        edges = cfg["edges"]

        for node in nodes:
            if (
                not isinstance(node, Mapping)
                or not isinstance(node.get("id"), (str, int))
            ):
                raise ValueError("Each CFG node must be an object with an 'id'.")
        known_ids = {node["id"] for node in nodes}
        if len(known_ids) != len(nodes):
            raise ValueError("CFG node IDs must be unique.")

        def sort_key(node: Mapping[str, Any]) -> tuple[int, float | str, str]:
            position = node.get("start_address", node.get("start_line"))
            if isinstance(position, (int, float)):
                return 0, float(position), str(node["id"])
            return 1, str(position or ""), str(node["id"])

        ordered_nodes = sorted(
            nodes,
            key=sort_key,
        )
        outgoing: dict[Any, list[Mapping[str, Any]]] = {}
        for edge in edges:
            if not isinstance(edge, Mapping) or "source" not in edge or "target" not in edge:
                raise ValueError("Each CFG edge must have 'source' and 'target'.")
            if edge["source"] not in known_ids:
                raise ValueError(f"CFG edge references missing source node: {edge['source']!r}")
            if edge["target"] not in known_ids:
                raise ValueError(f"CFG edge references missing target node: {edge['target']!r}")
            outgoing.setdefault(edge["source"], []).append(edge)

        parts: list[str] = []
        for node in ordered_nodes:
            parts.extend(("[BLOCK_START]", str(node["id"])))
            code = node.get("code")
            if code:
                parts.append(str(code))
            instructions = node.get("instructions")
            if instructions:
                parts.extend(str(instruction) for instruction in instructions)
            parts.append("[BLOCK_END]")

            for edge in sorted(
                outgoing.get(node["id"], ()),
                key=lambda item: (str(item["target"]), str(item.get("branch", ""))),
            ):
                edge_type = edge.get("edge_type", "unconditional")
                if edge_type == "conditional":
                    parts.append("[EDGE_COND]")
                    if edge.get("condition"):
                        parts.append(str(edge["condition"]))
                elif edge_type == "unconditional":
                    parts.append("[EDGE_UNCOND]")
                else:
                    raise ValueError(f"Unsupported CFG edge type: {edge_type!r}")
                parts.extend(("[JUMP_TARGET]", str(edge["target"])))

        return "\n".join(parts)

    def __call__(self, cfg: Mapping[str, Any] | str, **tokenizer_kwargs: Any) -> Any:
        """Render a CFG and pass the result to the wrapped tokenizer."""
        return self.tokenizer(self.render(cfg), **tokenizer_kwargs)

    def encode(self, cfg: Mapping[str, Any] | str, **kwargs: Any) -> Any:
        """Convenience counterpart to ``tokenizer.encode``."""
        return self.tokenizer.encode(self.render(cfg), **kwargs)

    def __getattr__(self, name: str) -> Any:
        tokenizer = self.__dict__.get("tokenizer")
        if tokenizer is None:
            raise AttributeError(name)
        return getattr(tokenizer, name)

    def __len__(self) -> int:
        return len(self.tokenizer)
