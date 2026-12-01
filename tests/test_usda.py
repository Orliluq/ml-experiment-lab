import pytest

from src.data import usda


@pytest.mark.parametrize(
    "label,expected",
    [("one", 1.0), ("four point five", 4.5), ("four.five", 4.5), ("five", 5.0), ("Two Point Five", 2.5)],
)
def test_crumb_score(label, expected):
    assert usda.crumb_score(label) == expected


def test_crumb_score_rejects_colour_labels():
    with pytest.raises(ValueError):
        usda.crumb_score("dark tan")


@pytest.mark.parametrize(
    "name,kind",
    [("10_gray.jpg", "processed_image"), ("3_pores.jpg", "processed_image"), ("3.jpg", "original_image"),
     ("bread_porosity_data.xlsx", "table"), ("breadmetadata1.m", "matlab_code")],
)
def test_classify_file(name, kind):
    assert usda.classify_file(name) == kind
