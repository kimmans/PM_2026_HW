"""JSON -> POWL converter with structural validation (mirrors Berti et al. S1-S6).

The LLM emits JSON conforming to powl_schema.json (enforced by XGrammar).
This module turns that JSON into a pm4py POWL object, validating:
  - operator arities (XOR >= 2 children, LOOP has body+redo)   [S3]
  - partial order edges form a DAG, indices in range            [S4]
  - activity labels are non-empty strings                       [S5]
"""
import json
from pm4py.objects.powl.obj import StrictPartialOrder, OperatorPOWL, Transition, SilentTransition
from pm4py.objects.process_tree.obj import Operator


class POWLValidationError(Exception):
    pass


def _build(node):
    t = node.get("type")
    if t == "activity":
        label = node.get("label")
        if not isinstance(label, str) or not label.strip():
            raise POWLValidationError("empty activity label")
        return Transition(label=label)
    if t == "silent":
        return SilentTransition()
    if t == "xor":
        children = node.get("children", [])
        if len(children) < 2:
            raise POWLValidationError("XOR needs >= 2 children")
        return OperatorPOWL(operator=Operator.XOR, children=[_build(c) for c in children])
    if t == "loop":
        if "body" not in node or "redo" not in node:
            raise POWLValidationError("LOOP needs body and redo")
        return OperatorPOWL(operator=Operator.LOOP,
                            children=[_build(node["body"]), _build(node["redo"])])
    if t == "partial_order":
        nodes = node.get("nodes", [])
        if not nodes:
            raise POWLValidationError("partial_order needs >= 1 node")
        built = [_build(n) for n in nodes]
        edges = node.get("edges", [])
        # index range + DAG check (S4)
        adj = {i: set() for i in range(len(built))}
        for e in edges:
            s, tgt = e
            if not (0 <= s < len(built) and 0 <= tgt < len(built)):
                raise POWLValidationError(f"edge index out of range: {e}")
            if s == tgt:
                raise POWLValidationError(f"self-loop edge: {e}")
            adj[s].add(tgt)
        # cycle detection (DFS)
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {i: WHITE for i in adj}
        def dfs(u):
            color[u] = GRAY
            for v in adj[u]:
                if color[v] == GRAY:
                    raise POWLValidationError("cycle in partial order")
                if color[v] == WHITE:
                    dfs(v)
            color[u] = BLACK
        for i in adj:
            if color[i] == WHITE:
                dfs(i)
        po = StrictPartialOrder(nodes=built)
        for s, tgt in edges:
            po.order.add_edge(built[s], built[tgt])
        return po
    raise POWLValidationError(f"unknown node type: {t}")


def json_to_powl(text_or_dict):
    """Parse JSON (string or dict) and return a POWL root. Raises POWLValidationError."""
    try:
        d = json.loads(text_or_dict) if isinstance(text_or_dict, str) else text_or_dict
    except json.JSONDecodeError as e:
        raise POWLValidationError(f"invalid JSON: {e}")
    if "root" not in d:
        raise POWLValidationError("missing 'root'")
    return _build(d["root"])


def collect_labels(node, acc=None):
    if acc is None:
        acc = set()
    t = node.get("type")
    if t == "activity":
        acc.add(node["label"])
    elif t == "xor":
        for c in node["children"]:
            collect_labels(c, acc)
    elif t == "loop":
        collect_labels(node["body"], acc)
        collect_labels(node["redo"], acc)
    elif t == "partial_order":
        for c in node["nodes"]:
            collect_labels(c, acc)
    return acc
