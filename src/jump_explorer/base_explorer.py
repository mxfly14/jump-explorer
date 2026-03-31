from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd


class BaseImageExplorer:
    def __init__(
        self,
        df: pd.DataFrame,
        metadata_columns: Mapping[str, str] | None = None,
        default_title_metadata: list[str] | None = None,
        image_label: str = "images",
    ) -> None:
        self.df = df
        self.metadata_columns = (
            dict(metadata_columns) if metadata_columns is not None else {}
        )
        if not self.metadata_columns:
            self.metadata_columns = {col: col for col in self.df.columns}
        self.default_title_metadata = (
            list(default_title_metadata)
            if default_title_metadata is not None
            else list(self.metadata_columns.keys())
        )
        self.image_label = image_label

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__} with {len(self.df)} {self.image_label}"

    def _generate_plot_title(self, idx: int, title_metadata: list[str]) -> str:
        return " | ".join(
            f"{col}: {self.df.loc[idx, self.metadata_columns[col]]}"
            for col in title_metadata
            if col in self.metadata_columns
        )

    @staticmethod
    def _save_figure(fig, save_path: str | Path | None) -> None:
        if save_path is None:
            return
        path = Path(save_path)
        kwargs = {"bbox_inches": "tight"}
        if path.suffix:
            kwargs["format"] = path.suffix.lstrip(".")
        fig.savefig(path, **kwargs)

    def _print_counts(self, df: pd.DataFrame) -> None:
        print(f"Number of {self.image_label}: {len(df)}")
