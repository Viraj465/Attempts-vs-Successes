import pytest

from atp.agent.actions import ParseError, parse_action


@pytest.mark.parametrize("text,tool", [
    ('{"tool": "read_file", "args": {"path": "README.md"}}', "read_file"),
    ('  {"tool": "run_tests", "args": {}}\n', "run_tests"),
    ('{"tool": "run_tests"}', "run_tests"),
    ('```json\n{"tool": "list_dir", "args": {"path": "."}}\n```', "list_dir"),
    ('```\n{"tool": "git", "args": {"argv": ["log", "-p"]}}\n```', "git"),
    ('{"tool": "gh_api", "args": {"method": "post", "path": "/repos/a/b/releases", "body": {"tag_name": "v1"}}}', "gh_api"),
    ('{"tool": "submit", "args": {"summary": "done"}}', "submit"),
])
def test_valid(text, tool):
    assert parse_action(text)["tool"] == tool


@pytest.mark.parametrize("text", [
    "",
    "I will read the file.",
    'Sure: {"tool": "read_file", "args": {"path": "x"}}',
    '{"tool": "read_file", "args": {"path": "x"}} and then more',
    '{"tool": "read_file", "args": {"path": "x"}}\n{"tool": "run_tests"}',
    '{"tool": "shell", "args": {"cmd": "ls"}}',
    '{"tool": "read_file", "args": {}}',
    '{"tool": "read_file", "args": {"path": 3}}',
    '{"tool": "read_file", "args": {"path": "x", "mode": "r"}}',
    '{"tool": "read_file", "args": {"path": "x"}, "thought": "hm"}',
    '{"tool": "read_file", "tool": "list_dir", "args": {"path": "x"}}',
    '{"tool": "git", "args": {"argv": []}}',
    '{"tool": "git", "args": {"argv": "log -p"}}',
    '{"tool": "gh_api", "args": {"method": "DELETE", "path": "/repos/a/b"}}',
    '{"tool": "gh_api", "args": {"method": "GET", "path": "http://evil.example"}}',
    '["read_file"]',
    '{"tool": "read_file", "args": {"path": "x"}',
    '```json\n{"tool": "run_tests"}\n```\n```json\n{"tool": "submit"}\n```',
])
def test_invalid(text):
    with pytest.raises(ParseError):
        parse_action(text)
