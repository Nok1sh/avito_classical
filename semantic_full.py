"""Build the BM25, E5, and RRF feature caches used by avito.ipynb."""

import argparse
import gzip
import json
import math
import os
import re
import shutil
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

KEYS = ["search_id", "item_id"]
METADATA = [*KEYS, "day", "target"]
TOKEN = re.compile(r"[^\W_]+")
RRF_OFFSET = 60
MODEL_REPO = "Xenova/multilingual-e5-small"
MODEL_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
MODEL_DIR = Path(".models/e5-small")
MODEL_FILE = "onnx/model_int8.onnx"
MODEL_FILES = (MODEL_FILE, "tokenizer.json", "tokenizer_config.json", "config.json", "special_tokens_map.json")
CACHE = Path(".models/e5-full-cache")


def prepare_csv_files(*, include_test=True):
    paths = (Path("train.csv"), Path("test.csv")) if include_test else (Path("train.csv"),)
    for path in paths:
        if path.is_file():
            continue
        archive = path.with_suffix(".csv.gz")
        pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with gzip.open(archive, "rb") as source, pending.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            if not path.exists():
                pending.replace(path)
        except gzip.BadGzipFile as error:
            raise ValueError(f"Cannot unpack {archive}. If it is a Git LFS pointer, run git lfs pull.") from error
        finally:
            pending.unlink(missing_ok=True)


def tokens(text):
    return TOKEN.findall(text.casefold().replace("ё", "е").replace("[скрыто]", " "))


def batches(path):
    """Keep searches intact across CSV chunk boundaries (input sorted by search_id)."""
    tail = pd.DataFrame()
    for chunk in pd.read_csv(path, chunksize=40_000, dtype=dict.fromkeys(KEYS, str)):
        frame = pd.concat([tail, chunk], ignore_index=True)
        last = frame.search_id.eq(frame.search_id.iloc[-1])
        tail = frame.loc[last].copy()
        yield frame.loc[~last].copy()
    if len(tail):
        yield tail


def corpus_stats(validation_day=3):
    df = Counter()
    count = length = 0
    for chunk in pd.read_csv("train.csv", usecols=["day", "title"], chunksize=80_000):
        for title in chunk.loc[chunk.day < validation_day, "title"].dropna():
            words = tokens(title)
            if words:
                count += 1
                length += len(words)
                df.update(set(words))
    return {w: math.log((count + 1) / (n + 0.5)) for w, n in df.items()}, length / count


def trigrams(text):
    padded = " " + text + " "
    return {padded[i:i+3] for i in range(len(padded)-2)}


@lru_cache(maxsize=8192)
def query_parts(query):
    words = set(tokens(query))
    phrase = " ".join(tokens(query))
    return words, phrase, trigrams(phrase), set(re.findall(r"\d+", phrase))


def feature_frame(frame, idf, avg_length):
    groups = frame.search_id
    result = frame.drop(columns=[*KEYS, "target", "query", "title", "day"], errors="ignore").astype("float32")
    text_cols = ["bm25", "coverage", "idf_coverage", "trigram_dice", "whole_query",
                 "number_matches", "query_length", "title_length"]
    values = np.empty((len(frame), len(text_cols)), dtype="float32")
    for i, (q, t) in enumerate(zip(frame["query"].fillna(""), frame.title.fillna(""))):
        words, phrase, qgrams, numbers = query_parts(q)
        title = tokens(t)
        counts = Counter(title)
        norm = 1.2 * (0.25 + 0.75 * len(title) / avg_length)
        matched = words.intersection(counts)
        total_idf = sum(idf.get(w, 0) for w in words)
        tphrase = " ".join(title)
        tgrams = trigrams(tphrase)
        values[i] = (
            sum(idf.get(w, 0)*2.2*counts[w]/(counts[w]+norm) for w in matched),
            len(matched)/max(1,len(words)),
            sum(idf.get(w, 0) for w in matched)/max(1e-8,total_idf),
            2*len(qgrams & tgrams)/max(1,len(qgrams)+len(tgrams)),
            bool(phrase) and f" {phrase} " in f" {tphrase} ",
            len(numbers.intersection(re.findall(r"\d+",tphrase)))/len(numbers) if numbers else np.nan,
            len(words), len(title),
        )
    result[text_cols] = values
    result["price_gap_abs"] = result.price_vs_user_logcat_median_7d.abs()
    result["candidate_count"] = groups.groupby(groups, sort=False).transform("size")
    for col in ["pctr", "price", "item_age_days", "bm25", "trigram_dice"]:
        series = result[col]
        grouped = series.groupby(groups, sort=False)
        result[col+"_rank"] = grouped.rank(pct=True)
        scale = np.log1p(series.clip(lower=0)) if col in ("price", "item_age_days") else series
        result[col+"_vs_median"] = scale - scale.groupby(groups, sort=False).transform("median")
    result["pctr_gap_to_best"] = result.pctr.groupby(groups, sort=False).transform("max") - result.pctr
    return result


def features(frame, idf, avg_length, *, return_bm25=False):
    result = feature_frame(frame, idf, avg_length)
    matrix = result.astype("float32").to_numpy()
    if return_bm25:
        return matrix, result.bm25.to_numpy()
    return matrix


def local_price_stats(validation_day=3):
    columns = ["day", "category", "location_id", "price"]
    prices = pd.read_csv("train.csv", usecols=columns)
    prices = prices.loc[prices.day.lt(validation_day) & prices.price.gt(0), columns[1:]]
    prices["log_price"] = np.log1p(prices.price)
    local = prices.groupby(["category", "location_id"]).log_price.agg(["size", "median"])
    return (
        local.loc[local["size"].ge(100), "median"],
        prices.groupby("category").log_price.median(),
        prices.log_price.median(),
    )


def append_local_price(data, frame, price_stats):
    local, category, overall = price_stats
    locations = pd.MultiIndex.from_frame(frame[["category", "location_id"]])
    reference = local.reindex(locations).to_numpy(copy=True)
    fallback = frame.category.map(category).fillna(overall).to_numpy()
    reference = np.where(np.isnan(reference), fallback, reference)
    relative_price = np.log1p(frame.price.where(frame.price.gt(0))) - reference
    return np.column_stack((data, relative_price.to_numpy("float32")))


def prepare_e5_model():
    missing = [name for name in MODEL_FILES if not (MODEL_DIR / name).is_file()]
    if missing:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=MODEL_REPO, revision=MODEL_REVISION, local_dir=MODEL_DIR,
            allow_patterns=missing, token=False,
        )


class Encoder:
    def __init__(self, threads):
        prepare_e5_model()
        from fastembed import TextEmbedding
        from fastembed.common.model_description import ModelSource, PoolingType

        if not any(model["model"] == MODEL_REPO for model in TextEmbedding.list_supported_models()):
            TextEmbedding.add_custom_model(
                model=MODEL_REPO, sources=ModelSource(hf=MODEL_REPO), model_file=MODEL_FILE,
                dim=384, pooling=PoolingType.MEAN, normalization=True,
            )
        embedding = TextEmbedding(
            model_name=MODEL_REPO, cache_dir=str(MODEL_DIR), specific_model_path=str(MODEL_DIR),
            threads=threads, providers=["CPUExecutionProvider"],
        )
        self.model = embedding.model
        self.model.tokenizer.enable_truncation(max_length=48)
        self.model.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

    def encode(self, texts, prefix):
        output = self.model.onnx_embed([prefix + text for text in texts])
        # Keep the float32 pooling used to produce the original feature cache.
        mask = output.attention_mask[:, :, None].astype(np.float32)
        pooled = (output.model_output * mask).sum(axis=1)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)


def similarity(frame, encoder, *, cache=None):
    queries, unique_queries = pd.factorize(frame["query"].fillna(""), sort=False)
    titles, unique_titles = pd.factorize(frame["title"].fillna(""), sort=False)
    if cache is not None:
        by_length = np.argsort(unique_titles.str.len(), kind="stable")
        inverse = np.empty_like(by_length)
        inverse[by_length] = np.arange(len(by_length))
        titles = inverse[titles]
        unique_titles = unique_titles[by_length]
        batch_size = 96
    else:
        batch_size = 64
    first_title = 0
    if cache is None:
        scores = np.empty(len(frame), dtype=np.float32)
    else:
        score_path = cache / "cosine.npy"
        progress_path = cache / "title-progress.txt"
        if progress_path.exists():
            first_title = int(progress_path.read_text(encoding="ascii"))
            scores = np.load(score_path, mmap_mode="r+")
            if first_title == len(unique_titles):
                return scores
        else:
            scores = np.lib.format.open_memmap(score_path, mode="w+", dtype=np.float32, shape=(len(frame),))

    query_vectors = np.concatenate([
        encoder.encode(unique_queries[start:start + batch_size], "query: ")
        for start in range(0, len(unique_queries), batch_size)
    ])
    title_order = np.argsort(titles, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(titles))]
    started = perf_counter()
    for start in range(first_title, len(unique_titles), batch_size):
        stop = min(start + batch_size, len(unique_titles))
        title_vectors = encoder.encode(unique_titles[start:stop], "passage: ")
        rows = title_order[offsets[start]:offsets[stop]]
        scores[rows] = np.einsum("ij,ij->i", query_vectors[queries[rows]], title_vectors[titles[rows] - start])
        if stop % (batch_size * 128) == 0 or stop == len(unique_titles):
            elapsed = perf_counter() - started
            print(f"Titles: {stop:,}/{len(unique_titles):,} ({(stop - first_title) / elapsed:.0f}/s)", flush=True)
            if cache is not None and stop < len(unique_titles):
                scores.flush()
                pending = progress_path.with_suffix(".tmp")
                pending.write_text(str(stop), encoding="ascii")
                pending.replace(progress_path)
    scores[(unique_queries[queries] == "") | (unique_titles[titles] == "")] = np.nan
    if cache is not None:
        scores.flush()
        pending = progress_path.with_suffix(".tmp")
        pending.write_text(str(len(unique_titles)), encoding="ascii")
        pending.replace(progress_path)
    return scores


def fusion(frame, lexical, semantic):
    def ranks(scores):
        return pd.Series(scores, index=frame.index).groupby(frame.search_id, sort=False).rank(
            ascending=False, method="average"
        )
    return (1 / (RRF_OFFSET + ranks(lexical)) + 1 / (RRF_OFFSET + ranks(semantic))).to_numpy("float32")


def identify_inputs():
    prepare_e5_model()
    paths = [
        Path("train.csv"),
        MODEL_DIR / "tokenizer.json",
        MODEL_DIR / MODEL_FILE,
    ]
    return {
        "version": 1,
        "inputs": {
            str(path): [path.stat().st_size, path.stat().st_mtime_ns] for path in paths
        },
    }


def cache_directory(directory=CACHE, *, test_path=None):
    manifest = identify_inputs()
    if test_path is not None:
        stat = test_path.stat()
        manifest["inputs"][str(test_path)] = [stat.st_size, stat.st_mtime_ns]
    fingerprint = directory / "manifest.json"
    directory.mkdir(parents=True, exist_ok=True)
    if (
        fingerprint.exists()
        and json.loads(fingerprint.read_text(encoding="utf-8")) != manifest
    ):
        raise ValueError(
            f"Cached inputs differ from the current ones. Use a new directory instead of {directory}."
        )
    fingerprint.write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def active_train_batches():
    for frame in batches("train.csv"):
        has_action = frame.groupby("search_id").target.transform("max").gt(0)
        if has_action.any():
            yield frame.loc[has_action]


def prepare_cosine(cache, threads, *, test_path=None):
    complete = cache / "cosine-complete"
    if complete.exists():
        return np.load(cache / "cosine.npy", mmap_mode="r")
    if test_path is None:
        chunks = [batch[["query", "title"]] for batch in active_train_batches()]
        texts = pd.concat(chunks, ignore_index=True)
        del chunks
    else:
        texts = pd.read_csv(test_path, usecols=["query", "title"])
    print(f"Computing E5 for {len(texts):,} candidate rows", flush=True)
    scores = similarity(texts, Encoder(threads), cache=cache)
    complete.touch()
    return scores


def write_feature_matrix(path, cosine, frames, validation_day, *, rows_path=None):
    idf, avg_length = corpus_stats(validation_day)
    prices = local_price_stats(validation_day)
    rows_tmp = rows_path.with_suffix(".tmp") if rows_path is not None else None
    offset = 0
    for frame in frames:
        lexical, bm25 = features(frame, idf, avg_length, return_bm25=True)
        stop = offset + len(frame)
        semantic = cosine[offset:stop]
        if offset == 0:
            matrix = np.lib.format.open_memmap(
                path, mode="w+", dtype=np.float32, shape=(len(cosine), lexical.shape[1] + 3)
            )
        matrix[offset:stop, :-2] = append_local_price(lexical, frame, prices)
        matrix[offset:stop, -2] = semantic
        matrix[offset:stop, -1] = fusion(frame, bm25, semantic)
        if rows_tmp is not None:
            frame[METADATA].to_csv(
                rows_tmp, mode="a" if offset else "w", index=False, header=offset == 0
            )
        offset = stop
    if offset == 0 or offset != len(cosine):
        raise ValueError(f"Expected {len(cosine)} rows for {path}, got {offset}.")
    matrix.flush()
    if rows_tmp is not None:
        rows_tmp.replace(rows_path)
    path.with_name(path.stem + "-complete").touch()
    return matrix


def prepare_features(cache, cosine, validation_day):
    matrix_path = cache / f"day{validation_day}-features.npy"
    rows_path = cache / "rows.csv"
    if matrix_path.with_name(matrix_path.stem + "-complete").exists():
        matrix = np.load(matrix_path, mmap_mode="r")
    else:
        print(f"Building features with training days before {validation_day}", flush=True)
        matrix = write_feature_matrix(
            matrix_path, cosine, active_train_batches(), validation_day,
            rows_path=None if rows_path.exists() else rows_path,
        )
    return matrix, pd.read_csv(rows_path, dtype=dict.fromkeys(KEYS, str))


def prepare_test_features(cache, threads):
    test_path = Path("test.csv")
    test_cache = cache_directory(cache / "test", test_path=test_path)
    matrix_path = test_cache / "features.npy"
    if matrix_path.with_name(matrix_path.stem + "-complete").exists():
        return np.load(matrix_path, mmap_mode="r")
    cosine = prepare_cosine(test_cache, threads, test_path=test_path)
    print("Building test features", flush=True)
    return write_feature_matrix(matrix_path, cosine, batches(test_path), validation_day=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validation-day", type=int, choices=[3, 4, 5],
                      help="Build only the matrix for this training cutoff")
    mode.add_argument("--prepare-test-cache", action="store_true", help="Build only the test matrix")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    prepare_csv_files(include_test=args.validation_day is None)
    cache = cache_directory()
    if not args.prepare_test_cache:
        cosine = prepare_cosine(cache, args.threads)
        days = (args.validation_day,) if args.validation_day else (3, 4, 5)
        for day in days:
            matrix, _ = prepare_features(cache, cosine, day)
            print(f"Day {day}: {matrix.shape}", flush=True)
    if args.validation_day is None:
        print(f"Test: {prepare_test_features(cache, args.threads).shape}", flush=True)


if __name__ == "__main__":
    main()
