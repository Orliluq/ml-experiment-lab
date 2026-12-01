"""Helpers for auditing the USDA-ARS bread image dataset (Ag Data Commons / figshare)."""

from __future__ import annotations

import re

import pandas as pd
import requests

FIGSHARE_ARTICLE_ID = 29251832
DATASET_DOI = "10.15482/USDA.ADC/29251832.v1"
PAPER_DOI = "10.1093/ijfood/vvag010"
FIGSHARE_API = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}"

_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def fetch_article(timeout: int = 60) -> dict:
    response = requests.get(FIGSHARE_API, timeout=timeout)
    response.raise_for_status()
    return response.json()


def classify_file(name: str) -> str:
    lower = name.lower()
    if re.fullmatch(r"\d+_(gray|pores)\.jpg", lower):
        return "processed_image"
    if lower.endswith(".jpg"):
        return "original_image"
    if lower.endswith(".xlsx"):
        return "table"
    if lower.endswith(".m"):
        return "matlab_code"
    if lower.endswith(".docx"):
        return "descriptor"
    return "other"


def file_inventory(article: dict) -> pd.DataFrame:
    rows = [
        {
            "order": i,
            "file_id": f["id"],
            "name": f["name"],
            "kind": classify_file(f["name"]),
            "size_KB": round(f["size"] / 1024, 1),
            "md5": f.get("supplied_md5") or f.get("computed_md5"),
            "download_url": f["download_url"],
        }
        for i, f in enumerate(article.get("files", []))
    ]
    return pd.DataFrame(rows)


def crumb_score(label: str) -> float:
    """Convert crumb folder labels ("four point five", "four.five", "five") to a number."""
    text = str(label).strip().lower().replace(" point ", ".")
    whole, _, frac = text.partition(".")
    if whole not in _NUMBER_WORDS or frac not in ("", "five"):
        raise ValueError(f"Unrecognised crumb label: {label!r}")
    return _NUMBER_WORDS[whole] + (0.5 if frac == "five" else 0.0)
