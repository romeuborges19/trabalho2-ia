import re
import holidays
import logging

from nltk.corpus import stopwords
from nltk import download
from nltk.tokenize import word_tokenize
from typing import TypedDict
from pydantic import BaseModel, Field


def get_logger():
    logger = logging.getLogger(__name__)
    formatter = logging.Formatter(
        "[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


download("stopwords")
download("punkt_tab")
pt_stopwords = stopwords.words("portuguese")


def pre_processing(content: str):
    content = re.sub(r"[^\w\s]", "", content).lower()
    return " ".join(
        [
            w
            for w in word_tokenize(content, language="portuguese")
            if w not in pt_stopwords
        ]
    )


br_holidays = holidays.BR()


def is_weekend(x):
    day = x.weekday()
    return day >= 5 or x in br_holidays


class RespostaLLM(BaseModel):
    decisao: str = Field(description="A decisão sugerida")
    motivo: str = Field(description="A justificativa para a decisão, em até 64 tokens")


class Position:
    LONG = "LONG"
    SHORT = "SHORT"
    UNKNOWN = "UNKNOWN"


class Entry(TypedDict):
    open: float
    close: float
    posicao: str
