"""Acceptance contract tests for sec14-scim-filter-grammar.

Every clause of the task acceptance wording is covered here, independent of the
public smoke tests in test_public.py. All cases use only the public API
(tokenize / parse / bind_attributes / evaluate / query / run_query / profile).

The same file is copied next to the pristine baseline package under
artifacts/report/compare/impls/baseline/ to prove the suite has teeth
(see artifacts/report/logs/contract-against-baseline.log).
"""

from __future__ import annotations

import copy

import pytest

from scimfilter import (
    MAX_COUNT,
    MAX_DEPTH,
    MAX_LENGTH,
    MAX_TOKENS,
    OPERATORS,
    STAGES,
    bind_attributes,
    evaluate,
    parse,
    profile,
    query,
    run_query,
    tokenize,
)

SCHEMA = {
    "userName": "string",
    "name.family": "string",
    "nickName": "string",
    "age": "int",
    "active": "bool",
}

RECORDS = [
    {"id": "r1", "userName": "Alice", "name": {"family": "Smith"}, "age": 30, "active": True},
    {"id": "r2", "userName": "bob", "name": {"family": "Jones"}, "age": 20, "active": False, "nickName": "Bobby"},
    {"id": "r3", "userName": "CAROL", "name": {"family": "smith"}, "age": 40, "active": True},
    {"id": "r4", "userName": "dave", "name": {"family": "SMITH"}, "age": 30, "active": False, "nickName": "d"},
    {"id": "r5", "userName": "erin", "name": {"family": "Lee"}, "nickName": "Erin"},
    {"id": "r6", "userName": "frank", "name": {"family": "lee"}, "age": 25, "active": True, "nickName": "FRANK"},
    {"id": "r7", "UserName": "Grace", "Name": {"Family": "Kim"}, "Age": 50, "Active": True},
    {"id": "r8", "userName": "henry", "name": {"family": "Brown"}, "age": True, "active": 1},
]

PUB_RECORDS = [
    {"userName": "Alice", "name": {"family": "Smith"}, "age": 30, "active": True},
    {"userName": "bob", "name": {"family": "Jones"}, "age": 20, "active": False},
    {"userName": "CAROL", "name": {"family": "smith"}, "age": 40, "active": True},
]


def bound(text, schema=None):
    return bind_attributes(parse(tokenize(text)), schema or SCHEMA)


def match_ids(text, records=None, schema=None):
    bound_ast = bound(text, schema)
    return [r["id"] for r in (records or RECORDS) if evaluate(bound_ast, r) is True]


def run(text, records=None, schema=None, **kwargs):
    return run_query(text, schema or SCHEMA, records or RECORDS, **kwargs)


# ================================================================ 1. lexing

def test_profile_budgets_match_acceptance():
    p = profile()
    assert p["stages"] == list(STAGES) == ["lex", "parse", "bind", "evaluate", "paginate"]
    assert p["operators"] == list(OPERATORS)
    assert len(OPERATORS) == 10
    assert p["max_length"] == MAX_LENGTH == 512
    assert p["max_tokens"] == MAX_TOKENS == 128
    assert p["max_depth"] == MAX_DEPTH == 8
    assert p["max_count"] == MAX_COUNT == 100


def test_length_range_1_to_512():
    assert tokenize("a" * 512)[0] == ("IDENT", "a" * 512)
    with pytest.raises(ValueError):
        tokenize("")
    with pytest.raises(ValueError):
        tokenize("a" * 513)
    with pytest.raises(ValueError):
        tokenize("   \t  ")


def test_token_count_limit_128():
    assert len(tokenize(" ".join(["a"] * 128))) == 128
    with pytest.raises(ValueError):
        tokenize(" ".join(["a"] * 129))


@pytest.mark.parametrize("op", ["eq", "ne", "co", "sw", "ew", "gt", "ge", "lt", "le"])
def test_all_ten_comparison_words_are_operators(op):
    tokens = tokenize("userName %s 1" % op)
    assert ("OP", op) in tokens


def test_pr_is_the_tenth_operator_without_rhs_token():
    assert tokenize("userName pr") == [("IDENT", "userName"), ("OP", "pr")]


def test_lexes_identifiers_strings_integers_bools_null_parens_logical_words():
    tokens = tokenize(
        'name.family eq "x" and age ge 30 or active eq true and x ne null'
    )
    kinds = [kind for kind, _ in tokens]
    assert "IDENT" in kinds and "STRING" in kinds and "NUMBER" in kinds
    assert "BOOL" in kinds and "NULL" in kinds
    assert "LPAREN" not in kinds and "RPAREN" not in kinds
    assert kinds.count("AND") == 2 and "OR" in kinds


def test_boolean_and_null_literal_values():
    assert tokenize("a eq true")[2] == ("BOOL", True)
    assert tokenize("a eq false")[2] == ("BOOL", False)
    assert tokenize("a eq null")[2] == ("NULL", None)


@pytest.mark.parametrize("source,decoded", [
    (r'x eq "a\"b"', 'a"b'),
    (r'x eq "a\\b"', "a\\b"),
    (r'x eq "a\/b"', "a/b"),
    (r'x eq "a\nb"', "a\nb"),
    (r'x eq "a\tb"', "a\tb"),
    (r'x eq "\""', '"'),
])
def test_the_five_supported_string_escapes(source, decoded):
    assert tokenize(source)[2][1] == decoded


@pytest.mark.parametrize("source", [
    r'x eq "bad\q"',
    r'x eq "bad\x41"',
    r'x eq "bad\A"',
    r'x eq "bad\0"',
    r'x eq "bad\a"',
    r'x eq "bad\?"',
    'x eq "open',
    'x eq "open\\"',
])
def test_other_escapes_and_unterminated_strings_are_rejected(source):
    with pytest.raises(ValueError):
        tokenize(source)


@pytest.mark.parametrize("source", ['x eq "y" @', "x eq 'y'", "x eq y;drop", "x eq y #"])
def test_unknown_characters_rejected(source):
    with pytest.raises(ValueError):
        tokenize(source)


# ================================================================ 2. parsing

def test_precedence_not_tightest_then_and_then_or():
    tree = parse(tokenize('a eq "1" or b eq "2" and c eq "3"'))
    assert tree["op"] == "or"
    assert tree["args"][0]["attr"] == "a"
    assert tree["args"][1]["op"] == "and"
    assert [n["attr"] for n in tree["args"][1]["args"]] == ["b", "c"]

    tree2 = parse(tokenize('a eq "1" and b eq "2" or c eq "3"'))
    assert tree2["op"] == "or"
    assert tree2["args"][0]["op"] == "and"
    assert tree2["args"][1]["attr"] == "c"

    neg = parse(tokenize('not a eq "1" and b eq true'))
    assert neg["op"] == "and"
    assert neg["args"][0]["op"] == "not"
    assert neg["args"][0]["arg"]["attr"] == "a"


def test_parentheses_change_association():
    grouped = parse(tokenize('(a eq "1" or b eq "2") and c eq "3"'))
    assert grouped["op"] == "and"
    assert grouped["args"][0]["op"] == "or"


def test_parenthesis_nesting_boundary_eight():
    ok = "(" * 8 + 'a eq "x"' + ")" * 8
    assert parse(tokenize(ok))["attr"] == "a"
    too_deep = "(" * 9 + 'a eq "x"' + ")" * 9
    with pytest.raises(ValueError):
        parse(tokenize(too_deep))


@pytest.mark.parametrize("source", [
    'a eq "x" extra',          # residual token
    'a eq "x" and',            # trailing logical word
    "(a eq \"x\"",             # unclosed left paren
    'a eq "x")',               # stray right paren
    "((()))",                  # empty groups
    "a pr 5",                  # pr must not take a right value -> residual
    "a eq",                    # missing right literal
    "not",                     # missing operand
    "and a eq \"x\"",          # leading logical word
    "(a eq \"x\" and)",        # missing right operand inside group
    'a eq "x" or',             # trailing or
])
def test_malformed_syntax_rejected(source):
    with pytest.raises(ValueError):
        parse(tokenize(source))


def test_pr_ast_has_no_value():
    assert parse(tokenize("age pr")) == {"op": "pr", "attr": "age"}


def test_parser_accepts_all_literal_kinds_as_rhs():
    assert parse(tokenize('a eq "s"'))["value"] == "s"
    assert parse(tokenize("a eq 42"))["value"] == 42
    assert parse(tokenize("a eq true"))["value"] is True
    assert parse(tokenize("a eq null"))["value"] is None


# ================================================================ 3. binding

def test_bind_matches_schema_case_insensitively_and_returns_canonical_path():
    assert bound('USERNAME eq "a"')["ast"]["attr"] == "userName"
    assert bound("UsErNaMe pr")["ast"]["attr"] == "userName"
    assert bound('NaMe.FaMiLy eq "x"')["ast"]["attr"] == "name.family"
    assert bound('NAME.FAMILY sw "s"')["ast"]["type"] == "string"


def test_bound_envelope_stage_prefix():
    out = bind_attributes(parse(tokenize('userName eq "a"')), SCHEMA)
    assert out["state"] == "bound"
    assert out["stage"] == "bind"
    assert out["stages"] == ["lex", "parse", "bind"]


@pytest.mark.parametrize("source", [
    "unknown eq 1",
    "UNKNOWN pr",
    "userName eq 1",            # string attr vs int literal
    "userName eq true",         # string attr vs bool literal
    "userName eq null",         # null has no schema type
    "userName co 5",            # string operator needs string rhs
    "userName sw true",
    "userName ew null",
    'age eq "30"',              # int attr vs string literal
    "age eq true",              # bool is not int
    "age ne false",
    'age gt "3"',               # ordering needs int rhs
    "age ge true",
    "age lt false",
    "age le null",
    "age co 3",                 # string-only operator on int attr
    "active eq 1",              # bool attr vs int literal
    'active eq "true"',
    "active ne 0",
    "active eq null",
    "name.family gt 1",
])
def test_binding_type_and_unknown_attribute_rules(source):
    with pytest.raises(ValueError):
        bound(source)


def test_binding_accepts_typed_comparisons():
    assert bound("age gt 30")["ast"] == {"op": "gt", "attr": "age", "value": 30, "type": "int"}
    assert bound("active eq false")["ast"]["value"] is False and bound("active eq false")["ast"]["type"] == "bool"
    assert bound('name.family ew "ee"')["ast"]["type"] == "string"
    assert bound("age pr")["ast"] == {"op": "pr", "attr": "age", "type": "int"}


def test_binding_rejects_invalid_schema():
    ast = parse(tokenize('userName eq "a"'))
    with pytest.raises(ValueError):
        bind_attributes(ast, {})
    with pytest.raises(ValueError):
        bind_attributes(ast, {"userName": "number"})


# ================================================================ 4. evaluation

STRING_CI_CASES = [
    ('userName eq "alice"', ["r1"]),
    ('userName eq "ALICE"', ["r1"]),
    ('USERNAME eq "alice"', ["r1"]),
    ('userName ne "alice"', ["r2", "r3", "r4", "r5", "r6", "r7", "r8"]),
    ('userName co "li"', ["r1"]),
    ('userName co "RO"', ["r3"]),
    ('userName sw "fr"', ["r6"]),
    ('userName ew "OB"', ["r2"]),
    ('name.family sw "sm"', ["r1", "r3", "r4"]),
    ('name.family ew "EE"', ["r5", "r6"]),
    ('NAME.FAMILY eq "SMITH"', ["r1", "r3", "r4"]),
]


@pytest.mark.parametrize("text,ids", STRING_CI_CASES)
def test_string_and_dotted_path_comparisons_are_case_insensitive(text, ids):
    assert match_ids(text) == ids


INT_CASES = [
    ("age gt 29", ["r1", "r3", "r4", "r7"]),
    ("age ge 30", ["r1", "r3", "r4", "r7"]),
    ("age lt 30", ["r2", "r6"]),
    ("age le 30", ["r1", "r2", "r4", "r6"]),
    ("age eq 30", ["r1", "r4"]),
    # r5 lacks age (undefined -> excluded); r8 stores bool True which is not an
    # integer, so equality is false and ne holds (complement of the typed equal).
    ("age ne 30", ["r2", "r3", "r6", "r7", "r8"]),
]


@pytest.mark.parametrize("text,ids", INT_CASES)
def test_integer_ordering_and_equality(text, ids):
    assert match_ids(text) == ids


def test_boolean_identity_comparison():
    assert match_ids("active eq true") == ["r1", "r3", "r6", "r7"]
    assert match_ids("active eq false") == ["r2", "r4"]
    # r8 stores integer 1 in a bool-typed field: not the boolean singleton True.
    assert evaluate(bound("active eq true"), RECORDS[7]) is False
    assert evaluate(bound("active eq false"), RECORDS[7]) is False


def test_boolean_value_is_not_an_integer_at_eval():
    # r8 has age=True; size comparison must treat it as non-integer.
    assert evaluate(bound("age lt 30"), RECORDS[7]) is False
    assert evaluate(bound("age gt 0"), RECORDS[7]) is False
    assert evaluate(bound("age eq 1"), RECORDS[7]) is False


PR_CASES = [
    ("age pr", ["r1", "r2", "r3", "r4", "r6", "r7", "r8"]),
    ("nickName pr", ["r2", "r4", "r5", "r6"]),
    ("name.family pr", ["r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8"]),
    ("UserName pr", ["r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8"]),
]


@pytest.mark.parametrize("text,ids", PR_CASES)
def test_presence_operator(text, ids):
    assert match_ids(text) == ids


def test_missing_attribute_all_comparisons_false_including_ne_and_not():
    r1 = RECORDS[0]  # no nickName
    assert evaluate(bound('nickName eq "x"'), r1) is False
    assert evaluate(bound('nickName ne "x"'), r1) is False
    assert evaluate(bound("nickName pr"), r1) is False
    # Negation must not flip the missing-attribute falsehood to true.
    assert evaluate(bound('not nickName eq "x"'), r1) is False
    assert evaluate(bound("not nickName ne \"x\""), r1) is False
    assert evaluate(bound("not nickName pr"), r1) is False

    r5 = RECORDS[4]  # no age, no active
    assert evaluate(bound("age pr"), r5) is False
    assert evaluate(bound("not age pr"), r5) is False
    assert evaluate(bound("active eq true"), r5) is False
    assert evaluate(bound("not active eq true"), r5) is False


def test_negation_on_present_attribute_works_normally():
    # r2 bob has userName "bob": eq "alice" is false -> not is true.
    assert evaluate(bound('not userName eq "alice"'), RECORDS[1]) is True
    assert evaluate(bound("not active eq true"), RECORDS[1]) is True


def test_precedence_and_grouping_change_match_sets():
    assert match_ids("active eq true or age ge 30 and nickName pr") == ["r1", "r3", "r4", "r6", "r7"]
    assert match_ids("(active eq true or age ge 30) and nickName pr") == ["r4", "r6"]
    assert match_ids('not nickName eq "x" and active eq true') == ["r6"]
    assert match_ids("not not age pr") == ["r1", "r2", "r3", "r4", "r6", "r7", "r8"]


def test_evaluation_is_deterministic():
    text = '(userName co "a" or age ge 25) and not active eq false'
    b = bound(text)
    for record in RECORDS:
        assert evaluate(b, record) == evaluate(b, copy.deepcopy(record))


# ================================================================ 5. pagination

def _page(text, **kwargs):
    return query(bound(text), RECORDS, **kwargs)


def test_pagination_starts_at_one_and_keeps_input_order():
    out = _page("userName pr", start_index=1, count=3)
    assert [r["id"] for r in out["Resources"]] == ["r1", "r2", "r3"]
    assert out["totalResults"] == 8
    assert out["startIndex"] == 1
    assert out["itemsPerPage"] == 3
    assert out["state"] == "completed" and out["stages"] == list(STAGES)

    page2 = _page("userName pr", start_index=2, count=2)
    assert [r["id"] for r in page2["Resources"]] == ["r2", "r3"]
    assert page2["totalResults"] == 8


def test_count_zero_returns_empty_page_but_keeps_filtered_total():
    out = _page("active eq true", start_index=1, count=0)
    assert out["Resources"] == []
    assert out["itemsPerPage"] == 0
    assert out["totalResults"] == 4


def test_paging_bounds():
    assert len(_page("userName pr", count=100)["Resources"]) == 8
    with pytest.raises(ValueError):
        _page("userName pr", start_index=0)
    with pytest.raises(ValueError):
        _page("userName pr", start_index=-1)
    with pytest.raises(ValueError):
        _page("userName pr", count=-1)
    with pytest.raises(ValueError):
        _page("userName pr", count=101)
    with pytest.raises(ValueError):
        _page("userName pr", start_index=True)
    with pytest.raises(ValueError):
        _page("userName pr", count=False)


def test_total_is_filtered_count_not_page_length():
    out = _page("active eq true", start_index=1, count=1)
    assert out["totalResults"] == 4
    assert out["itemsPerPage"] == 1
    assert [r["id"] for r in out["Resources"]] == ["r1"]

    beyond = _page("userName pr", start_index=100, count=10)
    assert beyond["totalResults"] == 8 and beyond["Resources"] == [] and beyond["itemsPerPage"] == 0


def test_public_fixture_pagination_scenarios():
    def pub_rows(text, **kwargs):
        return query(bind_attributes(parse(tokenize(text)),
                                      {"userName": "string", "name.family": "string",
                                       "age": "int", "active": "bool", "nickName": "string"}),
                     PUB_RECORDS, **kwargs)

    out = pub_rows("active eq true and age ge 30")
    assert out["totalResults"] == 2 and out["itemsPerPage"] == 2
    assert [r["userName"] for r in out["Resources"]] == ["Alice", "CAROL"]

    page = pub_rows("active eq true", start_index=2, count=1)
    assert page["totalResults"] == 2 and page["itemsPerPage"] == 1
    assert page["Resources"] == [PUB_RECORDS[2]]

    empty = pub_rows("active eq true", count=0)
    assert empty["totalResults"] == 2 and empty["itemsPerPage"] == 0 and empty["Resources"] == []


# ================================================================ 6. end-to-end chain / rejection contract

def test_run_query_success_envelope():
    out = run('active eq true and age ge 30', records=PUB_RECORDS,
               schema={"userName": "string", "name.family": "string", "age": "int",
                       "active": "bool", "nickName": "string"})
    assert out["state"] == "completed"
    assert out["stage"] == "paginate"
    assert out["stages"] == list(STAGES)
    assert out["totalResults"] == 2


def test_run_query_stops_at_lex_stage_with_empty_result():
    out = run(r'userName eq "bad\q"')
    assert out["state"] == "rejected" and out["stage"] == "lex"
    assert out["stages"] == ["lex"]
    assert out["Resources"] == [] and out["totalResults"] == 0 and out["itemsPerPage"] == 0


def test_run_query_stops_at_parse_stage_and_keeps_prior_prefix():
    out = run('userName eq "a" or (', records=PUB_RECORDS,
               schema={"userName": "string", "name.family": "string", "age": "int",
                       "active": "bool", "nickName": "string"})
    assert out["state"] == "rejected" and out["stage"] == "parse"
    assert out["stages"] == ["lex", "parse"]
    assert out["Resources"] == [] and out["totalResults"] == 0


@pytest.mark.parametrize("text", ["unknown eq 1", "userName eq 1", "nickName gt 5"])
def test_run_query_stops_at_bind_stage(text):
    out = run(text)
    assert out["state"] == "rejected" and out["stage"] == "bind"
    assert out["stages"] == ["lex", "parse", "bind"]
    assert out["Resources"] == []


@pytest.mark.parametrize("kwargs", [{"count": -1}, {"count": 101}, {"start_index": 0}])
def test_run_query_stops_at_paginate_stage(kwargs):
    out = run("userName pr", **kwargs)
    assert out["state"] == "rejected" and out["stage"] == "paginate"
    assert out["stages"] == list(STAGES)
    assert out["Resources"] == [] and out["totalResults"] == 0


def test_run_query_repeated_executions_are_identical_and_input_unchanged():
    text = '(active eq true or age gt 25) and nickName co "r"'
    records_snapshot = copy.deepcopy(RECORDS)
    first = run(text, start_index=1, count=3)
    second = run(text, start_index=1, count=3)
    assert first == second
    assert RECORDS == records_snapshot
    assert run(text) == run(text)
