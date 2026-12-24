"""Preprocess English MS MARCO queries for FlexNeuART."""

from functools import lru_cache
from pathlib import Path
import os

DEFAULT_TOKENIZER = "en_core_web_sm"
__all__ = ["DEFAULT_TOKENIZER", "process_query"]


@lru_cache(maxsize=None)
def _load_tokenizer(name_or_path: str):
    from flexneuart.io.stopwords import read_stop_words
    from flexneuart.text_proc.parse import SpacyTextParser

    scripts = Path(os.environ.get("FLEXNEUART_SCRIPTS_DIR", "~/flexneuart_scripts")).expanduser()
    stop_words = read_stop_words(str(scripts / "data" / "stopwords.txt"), lower_case=True)
    return SpacyTextParser(name_or_path, stop_words, keep_only_alpha_num=True, lower_case=True)


def process_query(
    query_id: str, text: str, *, tokenizer: str = DEFAULT_TOKENIZER
) -> dict[str, str]:
    """Return the same raw and lemmatized fields as MS MARCO preprocessing."""
    from flexneuart.config import DOCID_FIELD

    lemmas, _ = _load_tokenizer(tokenizer).proc_text(text)
    return {DOCID_FIELD: query_id, "text_raw": text, "text": lemmas}
