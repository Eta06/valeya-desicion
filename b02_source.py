"""Reproduce the independently licensed vocabulary. No private models or records."""

import hashlib
import json
import re
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

BASE = Path("outputs/clarification-repair/bilge-independent")
CACHE = BASE / "locales"
MASSIVE = Path("data/decision-corpus/downloads/massive-1.1.tar.gz")
URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
COMMIT = "11aadf6fc5096e39523e4e9b50fcf32cbfb7a84f"
LANGS = "tr-TR en-US es-ES de-DE fr-FR it-IT pt-PT ru-RU id-ID zh-CN ja-JP ko-KR nl-NL pl-PL sv-SE fi-FI el-GR fa-IR hu-HU is-IS".split()
LEGAL = {
    "event_name",
    "weather_descriptor",
    "transport_type",
    "food_type",
    "device_type",
    "currency_name",
    "house_place",
    "business_type",
    "news_topic",
    "music_genre",
    "order_type",
    "color_type",
    "game_name",
    "meal_type",
    "music_descriptor",
    "coffee_type",
    "ingredient",
    "cooking_type",
    "time_zone",
    "movie_type",
    "transport_agency",
}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def write(f, b):
    if f.exists():
        assert f.read_bytes() == b
    else:
        f.parent.mkdir(exist_ok=True, parents=True)
        with f.open("xb") as out:
            out.write(b)


def retrieve(f, url, limit):
    if f.exists():
        return
    data = urllib.request.urlopen(url, timeout=60).read(limit + 1)
    assert 0 < len(data) <= limit
    write(f, data)


def prepare():
    retrieve(MASSIVE, URL, 50000000)
    docs = {}
    checks = {"MASSIVE-1.1": digest(MASSIVE.read_bytes())}
    for f in ["LICENSE", "options/locale/TRANSLATORS"] + [
        f"options/locale/locale_{v}.json" for v in LANGS
    ]:
        local = CACHE / Path(f).name
        retrieve(
            local,
            f"https://raw.githubusercontent.com/go-gitea/gitea/{COMMIT}/{f}",
            2000000,
        )
        checks[f] = digest(local.read_bytes())
        if f.endswith(".json"):
            docs[local.stem.removeprefix("locale_")] = json.loads(local.read_bytes())
    # Use small nominal entities of ordinary activities. Never ingest identifiers,
    # contact details, ratings or worker records. Dev/test examples are ignored.
    banks = {}
    with tarfile.open(MASSIVE, "r:gz") as tar:
        for name in ["CITATION.md", "NOTICE.md", "LICENSE"]:
            write(BASE / "attribution" / name, tar.extractfile("1.1/" + name).read())
        wanted = {"1.1/data/" + v + ".jsonl" for v in LANGS}
        for name in tar.getnames():
            if name not in wanted:
                continue
            lang = Path(name).stem
            langbank = {}
            for line in tar.extractfile(name):
                r = json.loads(line)
                if r["partition"] != "train":
                    continue
                assert r["locale"] == lang
                for k, s in re.findall(r"\[([a-z_]+) : ([^]]+)\]", r["annot_utt"]):
                    text = " ".join(s.split())
                    if (
                        k in LEGAL
                        and 2 <= len(text) <= 21
                        and len(text.split()) <= 3
                        and all(
                            c.isalpha() or c in " '-" or 0x300 <= ord(c) < 0x370
                            for c in text
                        )
                    ):
                        langbank[text.casefold()] = (k, text)
            banks[lang] = [langbank[k] for k in sorted(langbank)]
    assert set(banks) == set(docs) == set(LANGS)
    for lang in LANGS:
        p = banks[lang]
        print(lang, len(p), len(Counter(k for k, _ in p)), len(docs[lang]))
        assert len(p) >= 90
    write(
        BASE / "independent-terms.json",
        json.dumps(
            dict(sources=checks, terms=banks), ensure_ascii=False, sort_keys=True
        ).encode(),
    )
    return banks, docs, checks


if __name__ == "__main__":
    prepare()
