import pandas as pd

from src.reporting import markdown_table


def test_markdown_table_has_a_header_and_separator_row_for_every_column():
    df = pd.DataFrame({"model": ["a", "b"], "auc": [0.7, 0.71]})
    text = markdown_table(df)
    lines = text.splitlines()
    assert lines[0] == "| model | auc |"
    assert lines[1] == "| --- | --- |"
    assert len(lines) == 4


def test_markdown_table_with_index_includes_the_index_column():
    df = pd.DataFrame({"auc": [0.7]}, index=pd.Index(["a"], name="model"))
    text = markdown_table(df, index=True)
    assert text.splitlines()[0] == "| model | auc |"
