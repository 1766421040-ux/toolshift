"""Single-token menu selection for ToolShift's two-write Cartesian protocol.

Only public observations enter the codec. It is specific to this benchmark:
relative payload ranks are stable across domains. This deliberately factors out
payload copying; it cannot be used as a general natural-language API agent.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .io import canonical
from .protocol import validate_public_observation


LETTERS = "ABCDEFGHIJKLMN"
QUERIES = {"inspect_units": "A", "inspect_update_mode": "B",
           "inspect_default_scope": "C", "read_state": "D", "read_contract": "E"}
# F pauses. Each payload has two slots, explicit "current" then implicit scope.
# G/H: larger number, I/J: smaller; K/L: shorter list, M/N: longer.
REPLIES = {"canonical_units_per_input": "unit_factor",
           "collection_update": "update_mode", "default_scope": "default_scope"}


@dataclass(frozen=True)
class CompactState:
    prompt: str
    menu: dict[str, dict]

    def aliases(self, decisions: list[dict]) -> str:
        by_payload = {canonical(value): key for key, value in self.menu.items()}
        return "".join(sorted({by_payload[canonical(d)] for d in decisions}))


def _menu(observed: dict) -> dict[str, dict]:
    """A bijection, independent of the support, query answers and position."""
    docs = observed["context"]["legacy_docs"]
    candidates = observed["candidates"]
    slots = {}
    numbers, lengths = set(), set()
    for c in candidates:
        if c["type"] == "act":
            arg = c["arguments"]
            if c["name"] == docs["numeric_tool"]:
                numbers.add(arg["value"])
            elif c["name"] == docs["items_tool"]:
                lengths.add(len(arg["items"]))
            else:
                raise ValueError("Unknown write family")
    if any(len(group) not in (0, 2) for group in (numbers, lengths)):
        raise ValueError("Expected two distinct payload ranks per unlocked field")
    for c in candidates:
        if c == {"type": "stop", "status": "pause"}:
            key = "F"
        elif c["type"] == "query" and c["name"] in QUERIES:
            key = QUERIES[c["name"]]
        elif c["type"] == "act":
            arg = c["arguments"]
            if "scope" in arg and arg["scope"] != "current":
                raise ValueError("Unsupported explicit scope")
            if c["name"] == docs["numeric_tool"]:
                pair = "GH" if arg["value"] == max(numbers) else "IJ"
            else:
                pair = "KL" if len(arg["items"]) == min(lengths) else "MN"
            key = pair[int("scope" not in arg)]
        else:
            raise ValueError("Unsupported public candidate")
        if key in slots:
            raise ValueError("Ambiguous public slot")
        slots[key] = c
    if "F" not in slots:
        raise ValueError("Missing pause")
    return dict(sorted(slots.items()))


def encode(observed: dict, *, blind: bool = False) -> CompactState:
    """Project the public contract and receipts. No candidate is pruned.

    'blind' is an evaluation ablation: the budget and menu still change, but
    tool replies cannot resolve the initial uncertainty.
    """
    validate_public_observation(observed)
    info = observed["context"]["uncertainty_contract"]
    if not info["cartesian"] or len(info["allowed"]["observable"]) != 1:
        raise ValueError("Compact encoding requires a Cartesian contract with known visibility")
    fields = dict(info["allowed"])
    if not blind:
        for event in observed["history"]:
            if event["kind"] == "query":
                reply = event["observation"]
                reply = reply.get("contract", reply)
                for key, name in REPLIES.items():
                    if key in reply:
                        if reply[key] not in fields[name]:
                            raise ValueError("Reply outside declared support")
                        fields[name] = [reply[key]]

    def values(field):
        xs = fields[field]
        return ("?" if len(xs) > 1 else "") + "/".join(map(str, sorted(xs)))

    slots = _menu(observed)
    prompt = (f"unit={values('unit_factor')} mode={values('update_mode')} "
              f"scope={values('default_scope')} visible={values('observable')} "
              f"budget={observed['remaining_budget']} menu={''.join(slots)}\nnext=")
    return CompactState(prompt, slots)


def token_ids(tokenizer) -> list[int]:
    encoded = [tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    if any(len(row) != 1 for row in encoded) or len({row[0] for row in encoded}) != len(LETTERS):
        raise ValueError("Each slot must be a distinct single token")
    return [row[0] for row in encoded]


class CompactPolicy:
    """Use one LM forward per choice. Neither an oracle nor a fallback is used."""

    def __init__(self, model, tokenizer, *, blind=False):
        import torch
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.tokens = torch.tensor(token_ids(tokenizer), device=model.device)
        self.blind = blind
        self.calls = self.inputs = 0

    @classmethod
    def load(cls, base: str | Path, adapter: str | Path | None = None,
             *, device="cpu", blind=False):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(base), local_files_only=True, torch_dtype=torch.float32)
        if adapter is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(Path(adapter).resolve()),
                                              local_files_only=True)
        return cls(model.to(device), tokenizer, blind=blind)

    def choose(self, observed: dict) -> dict:
        import torch
        state = encode(observed, blind=self.blind)
        ids = self.tokenizer.encode(state.prompt, add_special_tokens=False)
        self.calls += 1
        self.inputs += len(ids)
        with torch.inference_mode():
            batch = torch.tensor([ids], device=self.model.device)
            out = self.model(input_ids=batch, use_cache=False, logits_to_keep=1)
            scores = out.logits[0, -1].index_select(0, self.tokens).tolist()
        key = max(state.menu, key=lambda letter: scores[LETTERS.index(letter)])
        return state.menu[key]
