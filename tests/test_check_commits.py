import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("check_commits", Path(__file__).resolve().parents[1] / "tools" / "check_commits.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

SIGNED = "\n\nSigned-off-by: Ada <ada@example.org>"


def test_good_messages():
    assert cc.check_message("feat(lens): add zoom" + SIGNED, True) == []
    assert cc.check_message("fix(pipeline,orthography)!: drop the old decoder" + SIGNED, True) == []
    assert cc.check_message("docs: explain model sets", False) == []


def test_bad_messages():
    assert cc.check_message("Added zoom", False)
    assert cc.check_message("feat(lens): Add zoom", False)
    assert cc.check_message("feat(lens): add zoom.", False)
    assert cc.check_message("feat(nope): add zoom", False)
    assert cc.check_message("feat(lens): add zoom", True)          # no sign-off
    assert cc.check_message("feat(lens): add zoom\nbody" + SIGNED, True)  # no blank line
    assert cc.check_message("feat: " + "x" * 80, False)
