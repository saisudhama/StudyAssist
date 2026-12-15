from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import requests
from bs4 import BeautifulSoup

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover
    PdfReader = None


@dataclass
class LoadedDocument:
    source: str
    content: str


def load_uploaded_files(uploaded_files: Iterable[object]) -> List[LoadedDocument]:
    docs: List[LoadedDocument] = []
    for file_obj in uploaded_files:
        name = getattr(file_obj, "name", "uploaded_file")
        name_lc = name.lower()
        if name_lc.endswith(".pdf") and PdfReader is not None:
            docs.append(_load_pdf(file_obj, name))
        else:
            raw = file_obj.read()
            if isinstance(raw, bytes):
                content = raw.decode("utf-8", errors="ignore")
            else:
                content = str(raw)
            docs.append(LoadedDocument(source=name, content=content))
    return docs


def _load_pdf(file_obj: object, source_name: str) -> LoadedDocument:
    reader = PdfReader(file_obj)
    pages = [page.extract_text() or "" for page in reader.pages]
    return LoadedDocument(source=source_name, content="\n".join(pages))


def load_url(url: str, timeout: int = 20) -> LoadedDocument:
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    for script in soup(["script", "style", "noscript"]):
        script.extract()

    text = " ".join(soup.get_text(separator=" ").split())
    return LoadedDocument(source=url, content=text)

