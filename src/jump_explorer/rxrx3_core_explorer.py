from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from jump_explorer.base_explorer import BaseImageExplorer


def _ensure_list(value) -> list[str]:
    """channel_paths can be a list, numpy array, or a string repr of a list."""
    if isinstance(value, list):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    raise ValueError(
        "channel_paths must be a list, numpy array, or list-like string, "
        f"got: {type(value)}"
    )


class Rxrx3CoreExplorer(BaseImageExplorer):
    def __init__(
        self,
        channels_df_path: Path | pd.DataFrame | None = None,
        metadata_path: Path | pd.DataFrame | None = None,
        id_col: str = "image_id",
        paths_col: str = "channel_paths",
    ) -> None:
        if channels_df_path is None:
            channels_df_path = Path(
                "/projects/imagesets5/rxrx3_core/image_channels_genes.parquet"
            )
        if metadata_path is None:
            metadata_path = Path(
                "/projects/imagesets5/rxrx3_core/rxrx3_metadata_genes.csv"
            )

        df_paths = self._load_path(channels_df_path)
        df_meta = self._load_path(metadata_path)
        df_meta = self._prepare_metadata(df_meta)

        if id_col not in df_paths.columns:
            raise ValueError(f"Missing '{id_col}' in channels dataframe.")
        if paths_col not in df_paths.columns:
            raise ValueError(f"Missing '{paths_col}' in channels dataframe.")

        df = df_paths.merge(df_meta, on=id_col, how="left")

        metadata_columns = {
            col: col
            for col in df.columns
            if col not in {paths_col}
        }
        super().__init__(
            df=df,
            metadata_columns=metadata_columns,
            default_title_metadata=[
                "experiment_name",
                "plate",
                "address",
                "perturbation",
                "treatment",
                "gene",
            ],
            image_label="images",
        )

        self.id_col = id_col
        self.paths_col = paths_col
        self.n_channels = len(_ensure_list(self.df.iloc[0][self.paths_col]))
        self.channel_colors = [
            (0.1, 0.4, 1.0),  # DNA
            (0.0, 0.8, 0.3),  # ER
            (1.0, 0.2, 0.2),  # RNA
            (1.0, 0.7, 0.0),  # AGP
            (0.6, 0.2, 0.8),  # Mito
            (0.9, 0.9, 0.9),  # Protein
        ]

    @staticmethod
    def _load_path(path_or_df: Path | pd.DataFrame) -> pd.DataFrame:
        if isinstance(path_or_df, pd.DataFrame):
            return path_or_df
        if not isinstance(path_or_df, Path):
            raise TypeError("Path should be a pathlib Path to a CSV/Parquet file.")
        if path_or_df.suffix == ".csv":
            return pd.read_csv(path_or_df)
        if path_or_df.suffix in {".parquet", ""}:
            return pd.read_parquet(path_or_df)
        raise ValueError("Unsupported file format. Please provide a CSV or Parquet.")

    @staticmethod
    def _prepare_metadata(df_meta: pd.DataFrame) -> pd.DataFrame:
        df_meta = df_meta.copy()
        df_meta["image_id"] = (
            df_meta["experiment_name"].astype(str)
            + "/Plate"
            + df_meta["plate"].astype(str)
            + "/"
            + df_meta["address"].astype(str)
            + "_s1"
        )
        cols = [
            "experiment_name",
            "plate",
            "address",
            "gene",
            "treatment",
            "perturbation",
            "image_id",
        ]
        return df_meta[cols]

    @staticmethod
    def _read_image(path: str, as_float: bool = True) -> np.ndarray:
        arr = np.array(Image.open(path))
        if arr.ndim == 3:
            arr = arr[..., 0]
        if as_float:
            arr = arr.astype(np.float32)
        return arr

    @staticmethod
    def _normalize(img: np.ndarray, mode: str = "p1p99") -> np.ndarray:
        x = img.astype(np.float32)
        if mode in (None, "none"):
            mn, mx = x.min(), x.max()
            return (x - mn) / (mx - mn + 1e-8) if mx > mn else np.zeros_like(x)
        if mode == "minmax":
            mn, mx = x.min(), x.max()
            return (x - mn) / (mx - mn + 1e-8)
        if mode == "p1p99":
            lo, hi = np.percentile(x, [1, 99])
            x = np.clip(x, lo, hi)
            return (x - lo) / (hi - lo + 1e-8)
        if mode == "p0_5p99_5":
            lo, hi = np.percentile(x, [0.5, 99.5])
            x = np.clip(x, lo, hi)
            return (x - lo) / (hi - lo + 1e-8)
        raise ValueError(f"Unknown normalize mode: {mode}")

    def _get_channel_paths(self, idx: int) -> list[str]:
        return _ensure_list(self.df.loc[idx, self.paths_col])

    def _load_channels(self, idx: int) -> list[np.ndarray]:
        return [self._read_image(p) for p in self._get_channel_paths(idx)]

    def _merge_channels(
        self,
        channel_images: list[np.ndarray],
        channel_colors: list[tuple[float, float, float]] | None = None,
        weights: list[float] | None = None,
        normalize: str = "p1p99",
    ) -> np.ndarray:
        if channel_colors is None:
            channel_colors = self.channel_colors
        if weights is None:
            weights = [1.0] * len(channel_images)
        if len(channel_colors) != len(channel_images):
            raise ValueError("channel_colors must match number of channels.")
        if len(weights) != len(channel_images):
            raise ValueError("weights must match number of channels.")

        h, w = channel_images[0].shape
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        for i, img in enumerate(channel_images):
            norm = self._normalize(img, normalize)
            rgb += weights[i] * norm[..., None] * np.array(channel_colors[i])

        mx = rgb.max()
        if mx > 0:
            rgb /= mx
        return np.clip(rgb, 0, 1)

    def show(
        self,
        image_ids: str | Iterable[str],
        ncols: int = 3,
        figsize_per_image: tuple[int, int] = (10, 7),
        normalize: str = "p1p99",
        suptitle: bool = True,
        save_path: str | Path | None = None,
    ) -> None:
        if isinstance(image_ids, str):
            image_ids = [image_ids]
        else:
            image_ids = list(image_ids)

        for image_id in image_ids:
            subset = self.df[self.df[self.id_col] == image_id]
            if subset.empty:
                raise KeyError(f"image_id not found: {image_id}")
            idx = subset.index[0]
            chans = self._load_channels(idx)
            n = len(chans)
            nrows = int(np.ceil(n / ncols))

            fig, axes = plt.subplots(
                nrows,
                ncols,
                figsize=figsize_per_image,
                dpi=150,
                squeeze=False,
            )
            for ax in axes.ravel():
                ax.axis("off")
            for i, img in enumerate(chans):
                ax = axes[i // ncols][i % ncols]
                ax.imshow(self._normalize(img, normalize), cmap="gray")
            if suptitle:
                fig.suptitle(str(image_id), fontsize=12)
            fig.tight_layout()
            self._save_figure(fig, save_path)
            plt.show()

    def view_rgb6(
        self,
        image_ids: str | Iterable[str],
        channel_colors: list[tuple[float, float, float]] | None = None,
        weights: list[float] | None = None,
        figsize: tuple[int, int] = (6, 6),
        normalize: str = "p1p99",
        suptitle: bool = True,
        save_path: str | Path | None = None,
    ) -> None:
        if isinstance(image_ids, str):
            image_ids = [image_ids]
        else:
            image_ids = list(image_ids)

        if self.n_channels != 6:
            raise ValueError(f"Expected 6 channels, got {self.n_channels}")

        for image_id in image_ids:
            subset = self.df[self.df[self.id_col] == image_id]
            if subset.empty:
                raise KeyError(f"image_id not found: {image_id}")
            idx = subset.index[0]
            chans = self._load_channels(idx)
            rgb = self._merge_channels(
                chans,
                channel_colors=channel_colors,
                weights=weights,
                normalize=normalize,
            )
            fig, ax = plt.subplots(figsize=figsize, dpi=150)
            ax.imshow(rgb)
            ax.axis("off")
            if suptitle:
                ax.set_title(str(image_id), fontsize=11)
            plt.tight_layout()
            self._save_figure(fig, save_path)
            plt.show()

    def view_rgb6_grid(
        self,
        image_ids: Iterable[str],
        nrows: int | None = None,
        ncols: int | None = None,
        channel_colors: list[tuple[float, float, float]] | None = None,
        weights: list[float] | None = None,
        figsize: tuple[int, int] = (12, 12),
        normalize: str = "p1p99",
        title: str | None = None,
        save_path: str | Path | None = None,
    ) -> None:
        image_ids = list(image_ids)
        n_img = len(image_ids)

        if self.n_channels != 6:
            raise ValueError(f"Expected 6 channels, got {self.n_channels}")

        if nrows is None and ncols is None:
            ncols = int(np.ceil(np.sqrt(n_img)))
            nrows = int(np.ceil(n_img / ncols))
        elif nrows is None:
            nrows = int(np.ceil(n_img / ncols))
        elif ncols is None:
            ncols = int(np.ceil(n_img / nrows))

        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=figsize,
            dpi=150,
            squeeze=False,
        )
        for ax in axes.ravel():
            ax.axis("off")

        for idx, image_id in enumerate(image_ids):
            r = idx // ncols
            c = idx % ncols
            ax = axes[r][c]
            subset = self.df[self.df[self.id_col] == image_id]
            if subset.empty:
                raise KeyError(f"image_id not found: {image_id}")
            row_idx = subset.index[0]
            chans = self._load_channels(row_idx)
            rgb = self._merge_channels(
                chans,
                channel_colors=channel_colors,
                weights=weights,
                normalize=normalize,
            )
            ax.imshow(rgb)

        if title is not None:
            fig.suptitle(title, fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.96 if title else 1))
        self._save_figure(fig, save_path)
        plt.show()

    def _print_counts(self, df: pd.DataFrame) -> None:
        unique_experiments = df["experiment_name"].nunique()
        unique_plates = df["plate"].nunique()
        unique_genes = df["gene"].nunique()
        print(f"Number of images: {len(df)}")
        print(
            f"Experiments: {unique_experiments}, Plates: {unique_plates}, "
            f"Genes: {unique_genes}"
        )

    def plot_images(
        self,
        max_images: int = 10,
        title_metadata: list[str] | None = None,
        plot_channels: bool = False,
        normalize: str = "p1p99",
        save_path: str | Path | None = None,
        **metadata_filters,
    ) -> None:
        if title_metadata is None:
            title_metadata = self.default_title_metadata

        filtered_df = self.df
        for key, values in metadata_filters.items():
            if key in filtered_df.columns:
                if isinstance(values, list):
                    filtered_df = filtered_df[filtered_df[key].isin(values)]
                else:
                    filtered_df = filtered_df[filtered_df[key] == values]

        self._print_counts(filtered_df)

        indices = filtered_df.index.to_numpy()
        np.random.shuffle(indices)

        count = 0
        for idx in indices:
            if count >= max_images:
                break
            title = self._generate_plot_title(idx, title_metadata)

            if plot_channels:
                channel_images = self._load_channels(idx)
                n_total = len(channel_images) + 1
                ncols = 3
                nrows = int(np.ceil(n_total / ncols))
                fig, axes = plt.subplots(
                    nrows, ncols, figsize=(ncols * 4, nrows * 4), dpi=150
                )
                axes = np.array(axes).reshape(nrows, ncols)
                for ax in axes.ravel():
                    ax.axis("off")
                for i, img in enumerate(channel_images):
                    ax = axes[i // ncols][i % ncols]
                    ax.imshow(self._normalize(img, normalize), cmap="gray")
                    ax.set_title(f"Channel {i + 1}")
                merged = self._merge_channels(
                    channel_images, normalize=normalize
                )
                ax = axes[(n_total - 1) // ncols][(n_total - 1) % ncols]
                ax.imshow(merged)
                ax.set_title("Merged")
                fig.suptitle(title, fontsize=12)
                fig.tight_layout()
                self._save_figure(fig, save_path)
                plt.show()
            else:
                merged = self._merge_channels(
                    self._load_channels(idx), normalize=normalize
                )
                fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
                ax.imshow(merged)
                ax.axis("off")
                ax.set_title(title, fontsize=12)
                fig.tight_layout()
                self._save_figure(fig, save_path)
                plt.show()
            count += 1

    def plot_multiple_images(
        self,
        num_rows: int = 2,
        num_cols: int = 2,
        plot_title: bool = True,
        normalize: str = "p1p99",
        save_path: str | Path | None = None,
        **metadata_filters,
    ) -> None:
        filtered_df = self.df
        for key, values in metadata_filters.items():
            if key in filtered_df.columns:
                if isinstance(values, list):
                    filtered_df = filtered_df[filtered_df[key].isin(values)]
                else:
                    filtered_df = filtered_df[filtered_df[key] == values]

        indices = filtered_df.index.to_numpy()
        np.random.shuffle(indices)
        indices = indices[: min(num_rows * num_cols, len(indices))]

        figsize = (num_cols * 4, num_rows * 4)
        fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
        axes = np.array(axes).ravel()

        for ax_idx, ax in enumerate(axes):
            if ax_idx >= len(indices):
                ax.axis("off")
                continue
            idx = indices[ax_idx]
            merged = self._merge_channels(
                self._load_channels(idx), normalize=normalize
            )
            ax.imshow(merged)
            ax.axis("off")
            title = " | ".join(
                f"{key}: {self.df.loc[idx, self.metadata_columns[key]]}"
                for key in metadata_filters.keys()
                if key in self.metadata_columns
            )
            ax.set_title(title, fontsize=10)

        if plot_title:
            figure_title = " | ".join(
                f"{key}: {value}" for key, value in metadata_filters.items()
            )
            fig.suptitle(figure_title, fontsize=16)
        fig.tight_layout()
        self._save_figure(fig, save_path)
        plt.show()
