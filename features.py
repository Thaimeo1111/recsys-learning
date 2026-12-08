"""Ngày 13b: nguồn đặc trưng mới cho content-based.

Nguồn có sẵn (không rò rỉ):
  - năm phát hành tách từ title "Tên phim (1995)"; thuật ngữ thập kỷ "y:1990s";
  - độ mới của phim tại thời điểm gợi ý = năm của thời điểm đó − năm phát hành.
Nguồn ngoài (ngoài slides), IMDb non-commercial datasets (https://developer.imdb.com/non-commercial-datasets/),
nối qua links.csv (imdbId -> tconst "tt" + 7 chữ số):
  - title.crew.tsv.gz: đạo diễn, biên kịch (dữ kiện cố định của phim: không rò rỉ theo thời gian);
  - title.ratings.tsv.gz: điểm TB và số lượt vote **tổng hợp đến ngày tải** (2026-12-08): CÓ RÒ RỈ,
    chỉ dùng làm tham chiếu.
Dữ liệu tải về để ở data/imdb/ (không đưa vào git).
"""
import re
import numpy as np
import pandas as pd

IMDB_DIR = "data/imdb/"
YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def movie_years(movies):
    """Series movieId -> năm phát hành (float, NaN nếu title không có năm)."""
    y = movies.title.str.strip().str.extract(YEAR_RE, expand=False).astype(float)
    return pd.Series(y.to_numpy(), index=movies.movieId.to_numpy())


def decade_terms(movies):
    y = movie_years(movies).dropna()
    return pd.DataFrame({"movieId": y.index, "term": [f"y:{int(v) // 10 * 10}s" for v in y], "count": 1})


def _links(path="ml-latest-small/"):
    links = pd.read_csv(path + "links.csv", dtype={"imdbId": str})
    links["tconst"] = "tt" + links.imdbId.str.zfill(7)
    return links[["movieId", "tconst"]]


def imdb_crew_terms(kinds=("directors", "writers")):
    """Thuật ngữ đạo diễn "d:nm..." và biên kịch "w:nm..." cho phim MovieLens."""
    links = _links()
    crew = pd.read_csv(IMDB_DIR + "title.crew.tsv.gz", sep="\t", na_values="\\N", dtype=str)
    crew = crew[crew.tconst.isin(set(links.tconst))].merge(links, on="tconst")
    out = []
    for kind in kinds:
        pre = {"directors": "d:", "writers": "w:"}[kind]
        s = crew[["movieId", kind]].dropna()
        s = s.assign(term=s[kind].str.split(",")).explode("term")
        out.append(pd.DataFrame({"movieId": s.movieId, "term": pre + s.term, "count": 1}))
    return pd.concat(out, ignore_index=True).drop_duplicates(["movieId", "term"])


def imdb_ratings():
    """DataFrame movieId, averageRating, numVotes (CÓ RÒ RỈ: tổng hợp đến ngày tải)."""
    links = _links()
    r = pd.read_csv(IMDB_DIR + "title.ratings.tsv.gz", sep="\t", na_values="\\N")
    return r.merge(links, on="tconst")[["movieId", "averageRating", "numVotes"]]
