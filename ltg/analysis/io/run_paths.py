from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    parquet_dir: Path
    zarr_dir: Path
    records_dir: Optional[Path]
    judge_dir: Optional[Path]

    def zarr_path(self, model: str, dataset: str, language: str) -> Path:
        filename = f"{model}__{dataset}__{language}.zarr"
        return self.zarr_dir / filename

    def has_judge(self) -> bool:
        return self.judge_dir is not None and self.judge_dir.exists()


def resolve_run_paths(run_dir: str | Path) -> RunPaths:
    run = Path(run_dir).expanduser().resolve()
    if not run.exists():
        raise FileNotFoundError(f"Run directory not found: {run}")

    parquet_dir = run / "parquet"
    zarr_dir = run / "zarr"

    if not parquet_dir.exists():
        raise FileNotFoundError(f"Parquet directory not found: {parquet_dir}")
    if not zarr_dir.exists():
        raise FileNotFoundError(f"Zarr directory not found: {zarr_dir}")

    records_dir = parquet_dir / "records"
    if not records_dir.exists():
        records_dir = None

    judge_dir = parquet_dir / "judge"
    if not judge_dir.exists():
        judge_dir = None

    return RunPaths(
        run_dir=run,
        parquet_dir=parquet_dir,
        zarr_dir=zarr_dir,
        records_dir=records_dir,
        judge_dir=judge_dir,
    )


def find_zarr_datasets(run_paths: RunPaths) -> List[dict]:
    datasets = []
    if not run_paths.zarr_dir.exists():
        return datasets

    for p in run_paths.zarr_dir.iterdir():
        if p.is_dir() and p.suffix == ".zarr":
            parts = p.stem.split("__")
            if len(parts) >= 3:
                datasets.append({
                    "model": parts[0],
                    "dataset": parts[1],
                    "language": parts[2],
                    "path": p,
                })
            elif len(parts) == 2:
                datasets.append({
                    "model": parts[0],
                    "dataset": parts[1],
                    "language": "en",
                    "path": p,
                })
    return datasets


def find_records_partitions(run_paths: RunPaths) -> List[dict]:
    partitions = []
    if run_paths.records_dir is None or not run_paths.records_dir.exists():
        return partitions

    for model_dir in run_paths.records_dir.iterdir():
        if not model_dir.is_dir() or not model_dir.name.startswith("model="):
            continue
        model = model_dir.name.split("=", 1)[1]

        for ds_dir in model_dir.iterdir():
            if not ds_dir.is_dir() or not ds_dir.name.startswith("dataset="):
                continue
            dataset = ds_dir.name.split("=", 1)[1]

            for lang_dir in ds_dir.iterdir():
                if not lang_dir.is_dir() or not lang_dir.name.startswith("language="):
                    continue
                language = lang_dir.name.split("=", 1)[1]

                partitions.append({
                    "model": model,
                    "dataset": dataset,
                    "language": language,
                    "path": lang_dir,
                })

    return partitions


def find_judge_partitions(run_paths: RunPaths) -> List[dict]:
    partitions = []
    if run_paths.judge_dir is None or not run_paths.judge_dir.exists():
        return partitions

    for judge_model_dir in run_paths.judge_dir.iterdir():
        if not judge_model_dir.is_dir():
            continue

        for prompt_dir in judge_model_dir.iterdir():
            if not prompt_dir.is_dir():
                continue

            for model_dir in prompt_dir.iterdir():
                if not model_dir.is_dir() or not model_dir.name.startswith("model="):
                    continue
                model = model_dir.name.split("=", 1)[1]

                for ds_dir in model_dir.iterdir():
                    if not ds_dir.is_dir() or not ds_dir.name.startswith("dataset="):
                        continue
                    dataset = ds_dir.name.split("=", 1)[1]

                    for lang_dir in ds_dir.iterdir():
                        if not lang_dir.is_dir() or not lang_dir.name.startswith("language="):
                            continue
                        language = lang_dir.name.split("=", 1)[1]

                        partitions.append({
                            "model": model,
                            "dataset": dataset,
                            "language": language,
                            "path": lang_dir,
                            "judge_model": judge_model_dir.name,
                            "prompt_version": prompt_dir.name,
                        })

    return partitions