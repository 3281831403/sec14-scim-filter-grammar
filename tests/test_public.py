"""Public acceptance tests for the SCIM filter grammar."""

from __future__ import annotations

import pytest

from scimfilter import (
    STAGES,
    bind_attributes,
    evaluate,
    parse,
    profile,
    query,
    run_query,
    tokenize,
)

SCHEMA = {"userName": "string", "name.family": "string", "age": "int", "active": "bool", "nickName": "string"}
RECORDS = [
    {"userName": "Alice", "name": {"family": "Smith"}, "age": 30, "active": True},
    {"userName": "bob", "name": {"family": "Jones"}, "age": 20, "active": False},
    {"userName": "CAROL", "name": {"family": "smith"}, "age": 40, "active": True},
]


def bound(text, schema=None):
    return bind_attributes(parse(tokenize(text)), schema or SCHEMA)


def rows(text, **kwargs):
    return query(bound(text), RECORDS, **kwargs)


def test_lexer_handles_literals_and_escapes():
    tokens = tokenize('userName eq "a b" and age ge 30')
    assert [kind for kind, _ in tokens] == ["IDENT", "OP", "STRING", "AND", "IDENT", "OP", "NUMBER"]
    assert tokenize(r'name eq "a\"b"')[2][1] == 'a"b'
    assert tokenize("active eq true")[2] == ("BOOL", True)
    assert tokenize("nickName pr")[1] == ("OP", "pr")

    with pytest.raises(ValueError):
        tokenize("")
    with pytest.raises(ValueError):
        tokenize("userName eq " + "x" * 520)
    with pytest.raises(ValueError):
        tokenize('userName eq "open')
    with pytest.raises(ValueError):
        tokenize('userName eq "bad\\q"')
    with pytest.raises(ValueError):
        tokenize("userName eq \"a\" @ ")


def test_parser_precedence_grouping_and_depth():
    tree = parse(tokenize('userName eq "a" or userName eq "b" and active eq true'))
    assert tree["op"] == "or" and tree["args"][1]["op"] == "and"

    grouped = parse(tokenize('(userName eq "a" or userName eq "b") and active eq true'))
    assert grouped["op"] == "and" and grouped["args"][0]["op"] == "or"

    negated = parse(tokenize('not userName eq "a" and active eq true'))
    assert negated["op"] == "and" and negated["args"][0]["op"] == "not"

    with pytest.raises(ValueError):
        parse(tokenize('userName eq "a" extra'))
    with pytest.raises(ValueError):
        parse(tokenize('userName eq "a" and'))
    with pytest.raises(ValueError):
        parse(tokenize('(userName eq "a"'))
    with pytest.raises(ValueError):
        parse(tokenize("(" * 9 + 'userName eq "a"' + ")" * 9))


def test_string_evaluation_is_case_insensitive():
    assert evaluate(bound('USERNAME eq "alice"'), RECORDS[0]) is True
    with pytest.raises(ValueError):
        bound('nickName gt 5')
    assert evaluate(bound('userName eq "alice"'), RECORDS[0]) is True
    assert evaluate(bound('userName eq "ALICE"'), RECORDS[0]) is True
    assert evaluate(bound('name.family sw "smi"'), RECORDS[0]) is True
    assert evaluate(bound('userName co "aro"'), RECORDS[2]) is True
    assert evaluate(bound('userName ew "OB"'), RECORDS[1]) is True
    assert evaluate(bound('userName ne "alice"'), RECORDS[0]) is False
    assert evaluate(bound('nickName ne "x"'), RECORDS[0]) is False


def test_numeric_boolean_and_presence_operators():
    assert evaluate(bound("age gt 29"), RECORDS[0]) is True
    assert evaluate(bound("age ge 30"), RECORDS[0]) is True
    assert evaluate(bound("age lt 30"), RECORDS[0]) is False
    assert evaluate(bound("age le 30"), RECORDS[0]) is True
    assert evaluate(bound("active eq true"), RECORDS[0]) is True
    assert evaluate(bound("active eq false"), RECORDS[0]) is False
    assert evaluate(bound("age pr"), RECORDS[0]) is True
    assert evaluate(bound('not userName eq "alice"'), RECORDS[1]) is True


def test_query_pages_and_counts_filtered_rows():
    out = rows('active eq true and age ge 30')
    assert out["state"] == "completed" and out["stages"] == list(STAGES)
    assert out["totalResults"] == 2 and out["itemsPerPage"] == 2

    page = rows('active eq true', start_index=2, count=1)
    assert page["totalResults"] == 2 and page["startIndex"] == 2
    assert page["itemsPerPage"] == 1 and page["Resources"] == [RECORDS[2]]

    pair = rows('active eq true', start_index=1, count=2)
    assert pair["Resources"] == [RECORDS[0], RECORDS[2]]
    single = rows('active eq true', start_index=1, count=1)
    assert single["totalResults"] == 2 and single["Resources"] == [RECORDS[0]]

    empty = rows('active eq true', start_index=1, count=0)
    assert empty["totalResults"] == 2 and empty["itemsPerPage"] == 0 and empty["Resources"] == []

    with pytest.raises(ValueError):
        rows('active eq true', start_index=0)
    with pytest.raises(ValueError):
        rows('active eq true', start_index=1, count=101)
    with pytest.raises(ValueError):
        rows('active eq true', start_index=1, count=-1)

    failed = run_query('userName eq "a" or (', SCHEMA, RECORDS)
    assert failed["state"] == "rejected" and failed["stage"] == "parse"
    assert failed["stages"] == ["lex", "parse"]
    assert run_query("unknown eq 1", SCHEMA, RECORDS)["stage"] == "bind"
    assert run_query("userName eq 1", SCHEMA, RECORDS)["stage"] == "bind"
    assert profile()["max_depth"] == 8