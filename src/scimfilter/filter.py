"""SCIM filter grammar: tokenizing, parsing, binding, evaluation and paging."""

from __future__ import annotations

ERROR = "invalid scim filter"
STAGES = ("lex", "parse", "bind", "evaluate", "paginate")
OPERATORS = ("eq", "ne", "co", "sw", "ew", "gt", "ge", "lt", "le", "pr")
KEYWORDS = ("and", "or", "not")
TYPES = ("string", "int", "bool")
MAX_TOKENS = 128
MAX_DEPTH = 8
MAX_LENGTH = 512
MAX_COUNT = 100
MAX_ITEMS = 256


def _fail():
    raise ValueError(ERROR)


def profile():
    """Report filter vocabulary and parser budgets."""
    return {
        "stages": list(STAGES),
        "operators": list(OPERATORS),
        "types": list(TYPES),
        "max_tokens": MAX_TOKENS,
        "max_depth": MAX_DEPTH,
        "max_length": MAX_LENGTH,
        "max_count": MAX_COUNT,
    }


def tokenize(text):
    """Split a filter string into typed tokens."""
    if not isinstance(text, str) or not 1 <= len(text) <= MAX_LENGTH:
        _fail()
    tokens = []
    index = 0
    while index < len(text):
        char = text[index]
        if char in " \t":
            index += 1
            continue
        if char == "(":
            tokens.append(("LPAREN", "("))
            index += 1
        elif char == ")":
            tokens.append(("RPAREN", ")"))
            index += 1
        elif char == '"':
            index += 1
            out = []
            while index < len(text) and text[index] != '"':
                piece = text[index]
                if piece == "\\":
                    index += 1
                    if index >= len(text):
                        _fail()
                    escaped = text[index]
                    # 仅支持五种转义：\" \\ \/ \n \t；其余转义一律拒绝。
                    if escaped not in ('"', "\\", "/", "n", "t"):
                        _fail()
                    out.append({"n": "\n", "t": "\t"}.get(escaped, escaped))
                else:
                    out.append(piece)
                index += 1
            if index >= len(text):
                _fail()
            index += 1
            tokens.append(("STRING", "".join(out)))
        elif char == "-" or char.isdigit():
            start = index
            if char == "-":
                index += 1
            while index < len(text) and text[index].isdigit():
                index += 1
            if index == start or (char == "-" and index == start + 1):
                _fail()
            tokens.append(("NUMBER", int(text[start:index])))
        elif char.isalpha() or char == "_":
            start = index
            while index < len(text) and (text[index].isalnum() or text[index] in "_.-"):
                index += 1
            word = text[start:index]
            lowered = word.lower()
            if lowered in ("true", "false"):
                tokens.append(("BOOL", lowered == "true"))
            elif lowered == "null":
                tokens.append(("NULL", None))
            elif lowered in KEYWORDS:
                tokens.append((lowered.upper(), lowered))
            elif lowered in OPERATORS:
                tokens.append(("OP", lowered))
            else:
                tokens.append(("IDENT", word))
        else:
            _fail()
        if len(tokens) > MAX_TOKENS:
            _fail()
    if not tokens:
        _fail()
    return tokens


class _Parser:
    def __init__(self, tokens):
        if not isinstance(tokens, list) or not tokens:
            _fail()
        self.tokens = tokens
        self.index = 0
        self.depth = 0

    def _peek(self):
        return self.tokens[self.index][0] if self.index < len(self.tokens) else None

    def _take(self, kind=None):
        if self.index >= len(self.tokens):
            _fail()
        token = self.tokens[self.index]
        if kind is not None and token[0] != kind:
            _fail()
        self.index += 1
        return token

    def parse(self):
        node = self._or()
        if self.index != len(self.tokens):
            _fail()
        return node

    def _or(self):
        args = [self._and()]
        while self._peek() == "OR":
            self._take("OR")
            args.append(self._and())
        return args[0] if len(args) == 1 else {"op": "or", "args": args}

    def _and(self):
        args = [self._not()]
        while self._peek() == "AND":
            self._take("AND")
            args.append(self._not())
        return args[0] if len(args) == 1 else {"op": "and", "args": args}

    def _not(self):
        if self._peek() == "NOT":
            self._take("NOT")
            return {"op": "not", "arg": self._not()}
        return self._primary()

    def _primary(self):
        if self._peek() == "LPAREN":
            self._take("LPAREN")
            self.depth += 1
            if self.depth > MAX_DEPTH:
                _fail()
            node = self._or()
            self._take("RPAREN")
            self.depth -= 1
            return node
        return self._comparison()

    def _comparison(self):
        attr = self._take("IDENT")[1]
        op = self._take("OP")[1]
        if op == "pr":
            return {"op": "pr", "attr": attr}
        kind, value = self._take()
        if kind not in ("STRING", "NUMBER", "BOOL", "NULL"):
            _fail()
        return {"op": op, "attr": attr, "value": value}


def parse(tokens):
    """Parse tokens into a filter AST with or/and/not precedence."""
    return _Parser(tokens).parse()


def _canonical(attr, schema):
    lowered = attr.lower()
    for path in schema:
        if path.lower() == lowered:
            return path
    _fail()


def _bind(node, schema):
    op = node["op"]
    if op in ("and", "or"):
        return {"op": op, "args": [_bind(item, schema) for item in node["args"]]}
    if op == "not":
        return {"op": "not", "arg": _bind(node["arg"], schema)}
    path = _canonical(node["attr"], schema)
    kind = schema[path]
    if op == "pr":
        return {"op": "pr", "attr": path, "type": kind}
    value = node["value"]
    if op in ("co", "sw", "ew"):
        if kind != "string" or not isinstance(value, str):
            _fail()
    elif op in ("gt", "ge", "lt", "le"):
        if kind != "int" or not isinstance(value, int) or isinstance(value, bool):
            _fail()
    else:
        if isinstance(value, bool):
            if kind != "bool":
                _fail()
        elif isinstance(value, int):
            if kind != "int":
                _fail()
        elif isinstance(value, str):
            if kind != "string":
                _fail()
        elif value is None:
            _fail()
    return {"op": op, "attr": path, "value": value, "type": kind}


def bind_attributes(ast, schema):
    """Bind attribute paths to a typed schema."""
    if not isinstance(schema, dict) or not 1 <= len(schema) <= 32:
        _fail()
    for key, kind in schema.items():
        if not isinstance(key, str) or kind not in TYPES:
            _fail()
    return {"state": "bound", "stage": "bind", "stages": list(STAGES[:3]), "ast": _bind(ast, schema)}


_MISSING = object()


def _lookup(record, path):
    """Resolve a (case-insensitive, dot-separated) attribute path.

    Returns _MISSING when any path segment does not resolve; a present value
    (including an explicit None) is returned as-is.
    """
    node = record
    for part in path.split("."):
        if not isinstance(node, dict):
            return _MISSING
        found = None
        for key in node:
            if key.lower() == part.lower():
                found = key
                break
        if found is None:
            return _MISSING
        node = node[found]
    return node


def _equal(left, right, kind):
    if kind == "string":
        return (
            isinstance(left, str)
            and isinstance(right, str)
            and left.lower() == right.lower()
        )
    if kind == "int":
        return isinstance(left, int) and not isinstance(left, bool) and left == right
    return isinstance(left, bool) and left is right


def _evaluate(node, record):
    """Evaluate a bound AST.

    Returns True/False for grounded comparisons and None for an undefined
    comparison whose attribute path is missing. The undefined state propagates
    through not/and/or so a missing-attribute comparison can never become true
    via negation; the public evaluate()/query() coerce None to False.
    """
    op = node["op"]
    if op == "and":
        results = [_evaluate(item, record) for item in node["args"]]
        if any(result is False for result in results):
            return False
        if any(result is None for result in results):
            return None
        return True
    if op == "or":
        results = [_evaluate(item, record) for item in node["args"]]
        if any(result is True for result in results):
            return True
        if any(result is None for result in results):
            return None
        return False
    if op == "not":
        inner = _evaluate(node["arg"], record)
        if inner is None:
            return None
        return not inner
    value = _lookup(record, node["attr"])
    if op == "pr":
        # 缺失返回 None（未定义态），使 not 不能把“存在为假”翻成真。
        return True if value is not _MISSING else None
    if value is _MISSING:
        # 属性缺失：其余比较一律为假（未定义），且不被取反翻真。
        return None
    expected = node["value"]
    kind = node["type"]
    if op in ("eq", "ne"):
        same = _equal(value, expected, kind)
        return same if op == "eq" else not same
    if op in ("co", "sw", "ew"):
        if kind != "string" or not isinstance(value, str) or not isinstance(expected, str):
            return False
        left = value.lower()
        right = expected.lower()
        if op == "co":
            return right in left
        if op == "sw":
            return left.startswith(right)
        return left.endswith(right)
    if kind != "int" or not isinstance(value, int) or isinstance(value, bool):
        return False
    if op == "gt":
        return value > expected
    if op == "ge":
        return value >= expected
    if op == "lt":
        return value < expected
    return value <= expected


def evaluate(ast, record):
    """Evaluate a bound filter against one resource record."""
    if isinstance(ast, dict) and ast.get("state") == "bound":
        ast = ast["ast"]
    if not isinstance(record, dict):
        _fail()
    return _evaluate(ast, record) is True


def query(bound, records, start_index=1, count=50):
    """Filter, page and count a record list."""
    if bound.get("state") != "bound":
        return bound
    if not isinstance(records, list) or len(records) > MAX_ITEMS:
        _fail()
    if not isinstance(start_index, int) or isinstance(start_index, bool) or start_index < 1:
        _fail()
    if not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= MAX_COUNT:
        _fail()
    matched = [record for record in records if _evaluate(bound["ast"], record) is True]
    # 起始序号从 1 开始；count=0 时切片为空资源，但 totalResults 仍是过滤后总数。
    start = start_index - 1
    page = matched[start:start + count]
    return {
        "state": "completed",
        "stage": "paginate",
        "stages": list(STAGES),
        "totalResults": len(matched),
        "startIndex": start_index,
        "itemsPerPage": len(page),
        "Resources": page,
    }


def _rejected(stage, reason):
    return {
        "state": "rejected",
        "stage": stage,
        "stages": list(STAGES[: STAGES.index(stage) + 1]),
        "reason": reason,
        "totalResults": 0,
        "startIndex": 1,
        "itemsPerPage": 0,
        "Resources": [],
    }


def run_query(text, schema, records, start_index=1, count=50):
    """Drive lex, parse, bind, evaluate and paginate."""
    try:
        tokens = tokenize(text)
    except ValueError:
        return _rejected("lex", "malformed_filter")
    try:
        ast = parse(tokens)
    except ValueError:
        return _rejected("parse", "malformed_syntax")
    try:
        bound = bind_attributes(ast, schema)
    except ValueError:
        return _rejected("bind", "unknown_attribute")
    try:
        return query(bound, records, start_index, count)
    except ValueError:
        return _rejected("paginate", "malformed_paging")