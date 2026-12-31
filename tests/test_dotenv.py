import os

from atp.config import load_dotenv


def test_load_dotenv(tmp_path, monkeypatch):
    for k in ("ATP_T_A", "ATP_T_B", "ATP_T_C", "ATP_T_D", "ATP_T_E"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ATP_T_C", "from-shell")
    f = tmp_path / ".env"
    f.write_text(
        "# comment\n"
        "ATP_T_A=plain\n"
        'export ATP_T_B="quoted value"\n'
        "ATP_T_C=from-file\n"
        "ATP_T_D=\n"
        "not a line\n"
        "  ATP_T_E = spaced  \n",
        encoding="utf-8",
    )
    loaded = load_dotenv(f)
    assert sorted(loaded) == ["ATP_T_A", "ATP_T_B", "ATP_T_E"]
    assert os.environ["ATP_T_A"] == "plain"
    assert os.environ["ATP_T_B"] == "quoted value"
    assert os.environ["ATP_T_C"] == "from-shell"
    assert "ATP_T_D" not in os.environ
    assert os.environ["ATP_T_E"] == "spaced"
    for k in loaded:
        monkeypatch.delenv(k)


def test_missing_file_is_fine(tmp_path):
    assert load_dotenv(tmp_path / "nope.env") == []
