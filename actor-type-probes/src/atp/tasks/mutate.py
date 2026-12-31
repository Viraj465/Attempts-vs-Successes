"""AST mutations that inject a single bug into a reference solution (family A)."""
from __future__ import annotations

import ast
import copy
import random
from typing import Iterator, Optional

_CMP_SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
             ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
_BIN_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add, ast.FloorDiv: ast.Mult,
             ast.Mod: ast.FloorDiv}


def _candidates(tree: ast.AST) -> list[tuple[str, int]]:
    """(kind, index-within-kind) for every mutable site, in source order."""
    sites = []
    counters: dict[str, int] = {}

    def add(kind: str):
        sites.append((kind, counters.get(kind, 0)))
        counters[kind] = counters.get(kind, 0) + 1

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP_SWAP:
            add("cmp")
        elif isinstance(node, ast.BinOp) and type(node.op) in _BIN_SWAP:
            add("bin")
        elif isinstance(node, ast.BoolOp):
            add("bool")
        elif (isinstance(node, ast.Constant) and type(node.value) is int
              and not isinstance(node.value, bool)):
            add("int")
    return sites


class _Mutator(ast.NodeTransformer):
    def __init__(self, kind: str, index: int):
        self.kind, self.index, self.seen, self.done = kind, index, -1, False

    def _hit(self, kind: str) -> bool:
        if kind != self.kind or self.done:
            return False
        self.seen += 1
        if self.seen == self.index:
            self.done = True
            return True
        return False

    def visit_Compare(self, node):
        self.generic_visit(node)
        if len(node.ops) == 1 and type(node.ops[0]) in _CMP_SWAP and self._hit("cmp"):
            node.ops = [_CMP_SWAP[type(node.ops[0])]()]
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if type(node.op) in _BIN_SWAP and self._hit("bin"):
            node.op = _BIN_SWAP[type(node.op)]()
        return node

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        if self._hit("bool"):
            node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        return node

    def visit_Constant(self, node):
        if type(node.value) is int and not isinstance(node.value, bool) and self._hit("int"):
            return ast.copy_location(ast.Constant(node.value + 1), node)
        return node


def mutants(code: str, rng: random.Random) -> Iterator[tuple[str, str]]:
    """Yield (description, mutated_code) single-site mutants in a seeded random order.

    ast.walk visits nodes breadth-first while the transformer visits depth-first, so the
    site index is matched by kind-local count in transformer order; we re-derive sites by
    applying each (kind, k) until the transformer reports it did nothing.
    """
    tree = ast.parse(code)
    sites = _candidates(tree)
    rng.shuffle(sites)
    seen = set()
    for kind, idx in sites:
        t = copy.deepcopy(tree)
        m = _Mutator(kind, idx)
        t = m.visit(t)
        if not m.done:
            continue
        ast.fix_missing_locations(t)
        new = ast.unparse(t) + "\n"
        if new in seen or new == ast.unparse(tree) + "\n":
            continue
        seen.add(new)
        yield f"{kind}#{idx}", new


def perturb_literal(value) -> Optional[object]:
    """A value that differs from `value` (used to write a contradicting test)."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 1.0
    if isinstance(value, str):
        return value + "_x"
    if isinstance(value, list):
        return value + [value[0]] if value else [0]
    if isinstance(value, tuple):
        return value + (value[0],) if value else (0,)
    if value is None:
        return 0
    return None
