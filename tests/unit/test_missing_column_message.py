"""What a reader is told when they name a column that is not there."""

from nexus.core.text import no_such_column

COLUMNS = ["age", "condition", "sex", "stage", "subject", "time"]


def test_a_near_miss_is_suggested() -> None:
    message = no_such_column("conditon", COLUMNS)
    assert "has no column 'conditon'" in message
    assert "Did you mean 'condition'?" in message
    assert "It has: age, condition, sex, stage, subject, time." in message


def test_a_name_like_nothing_there_gets_the_list_without_a_suggestion() -> None:
    message = no_such_column("gene_expression_value", COLUMNS)
    assert "Did you mean" not in message
    assert "It has: age, condition" in message


def test_a_long_table_shows_twelve_and_counts_the_rest() -> None:
    message = no_such_column("nothing", [f"column_{index:02d}" for index in range(30)])
    assert message.count("column_") == 12
    assert "and 18 more." in message


def test_several_missing_names_are_named_together() -> None:
    message = no_such_column(["height", "weight"], COLUMNS, purpose="to adjust for")
    assert "has no columns 'height', 'weight' to adjust for." in message
    assert "Did you mean" not in message


def test_metadata_with_no_columns_at_all_says_so() -> None:
    assert no_such_column("age", []) == "The metadata has no column 'age', and no columns at all."


def test_the_place_can_be_named() -> None:
    assert "The compound table has no column 'smiles'" in no_such_column(
        "smiles", ["SMILES"], where="compound table"
    )
