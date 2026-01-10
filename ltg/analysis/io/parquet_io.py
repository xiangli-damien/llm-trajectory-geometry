import pandas as pd
import pyarrow.dataset as ds
from pathlib import Path
from typing import Sequence, Optional, List


def read_parquet_dataset(path: Path, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Parquet path not found: {path}")

    dset = ds.dataset(path, format="parquet")
    if columns is not None:
        available = set(dset.schema.names)
        columns = [c for c in columns if c in available]
        if not columns:
            columns = None

    table = dset.to_table(columns=columns)
    return table.to_pandas()


def read_parquet_dir(path: Path, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Parquet directory not found: {path}")

    if path.is_file():
        df = pd.read_parquet(path, columns=columns)
        return df

    parquet_files = list(path.glob("*.parquet"))
    if not parquet_files:
        part_files = list(path.glob("part-*.parquet"))
        if part_files:
            parquet_files = part_files

    if not parquet_files:
        return read_parquet_dataset(path, columns)

    dfs = []
    for pf in sorted(parquet_files):
        df = pd.read_parquet(pf, columns=columns)
        dfs.append(df)

    if not dfs:
        return pd.DataFrame()

    return pd.concat(dfs, ignore_index=True)


def read_records(records_path: Path, model: str, dataset: str, language: str) -> pd.DataFrame:
    partition_path = records_path / f"model={model}" / f"dataset={dataset}" / f"language={language}"
    if partition_path.exists():
        return read_parquet_dir(partition_path)

    partition_path_no_lang = records_path / f"model={model}" / f"dataset={dataset}"
    if partition_path_no_lang.exists():
        df = read_parquet_dir(partition_path_no_lang)
        if "language" in df.columns:
            df = df[df["language"] == language]
        return df

    return pd.DataFrame()


def read_judge(judge_path: Path, model: str, dataset: str, language: str) -> pd.DataFrame:
    if not judge_path.exists():
        return pd.DataFrame()

    for judge_model_dir in judge_path.iterdir():
        if not judge_model_dir.is_dir():
            continue

        for prompt_dir in judge_model_dir.iterdir():
            if not prompt_dir.is_dir():
                continue

            partition = prompt_dir / f"model={model}" / f"dataset={dataset}" / f"language={language}"
            if partition.exists():
                return read_parquet_dir(partition)

    return pd.DataFrame()


def list_available_datasets(records_path: Path) -> List[dict]:
    datasets = []
    if not records_path.exists():
        return datasets

    for model_dir in records_path.iterdir():
        if not model_dir.is_dir() or not model_dir.name.startswith("model="):
            continue
        model = model_dir.name.split("=", 1)[1]

        for ds_dir in model_dir.iterdir():
            if not ds_dir.is_dir() or not ds_dir.name.startswith("dataset="):
                continue
            dataset_name = ds_dir.name.split("=", 1)[1]

            for lang_dir in ds_dir.iterdir():
                if not lang_dir.is_dir() or not lang_dir.name.startswith("language="):
                    continue
                language = lang_dir.name.split("=", 1)[1]

                datasets.append({
                    "model": model,
                    "dataset": dataset_name,
                    "language": language,
                })

    return datasets