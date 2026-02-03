# JUMP Explorer

JUMP Explorer is a small utility for exploring and visualizing images from the JUMP Cell Painting dataset. It loads image-level metadata, merges it with plate metadata when requested, and renders merged multi-channel images or per-channel views with optional perturbation context.

## Features

- Load image and metadata tables from CSV or Parquet
- Merge JUMP image and metadata tables for richer annotations
- Render merged 5-channel images or per-channel views
- Display perturbation details for compounds, ORF, or CRISPR plates
- Filter and sample images by metadata fields
- Analyze embeddings with `EmbeddingManager`
- Explore RxRx3 core images with `Rxrx3CoreExplorer`

## Installation

Create and activate a virtual environment with Poetry, then install dependencies.

```bash
poetry install
poetry shell
```

Notes:
- `rdkit` can be installed from conda or a compatible wheel if it is not available on your platform. If you use conda, point Poetry at that Python with `poetry env use /path/to/python`.
- `opencv-python` provides `cv2` for image loading.

## Quick Start

```python
from jump_explorer import JumpExplorer

jump_explo = JumpExplorer()
# show a few random merged images
jump_explo.plot_images(max_images=3)

# plot per-channel images and show perturbation context
jump_explo.plot_images(max_images=2, plot_channels=True, plot_perturbations=True)
```

## RxRx3 Core Quick Start

```python
from jump_explorer import Rxrx3CoreExplorer

rxrx = Rxrx3CoreExplorer()
rxrx.plot_images(max_images=3)
rxrx.view_rgb6_grid(
    rxrx.df.sample(9)["image_id"].to_list(),
    figsize=(6, 6),
    title="Sample RxRx3 images",
)
```

## EmbeddingManager Quick Start

```python
from jump_explorer import EmbeddingManager

manager = EmbeddingManager(df="/path/to/metadata.parquet", entity="well")
manager.load("embeddings", "/path/to/embeddings.npy")
manager.plot_dimensionality_reduction("embeddings", reduction_method="PCA")
```

## Default Data Paths

By default, `JumpExplorer()` uses the following locations:

- Images table: `/projects/cpjump1/jump/load_data/final`
- Metadata table: `/projects/cpjump1/jump/metadata/complete_metadata.csv`

Override them by passing paths when you instantiate the class.

By default, `Rxrx3CoreExplorer()` uses:

- Channels table: `/projects/imagesets5/rxrx3_core/image_channels_genes.parquet`
- Metadata table: `/projects/imagesets5/rxrx3_core/rxrx3_metadata_genes.csv`

## Useful Methods

```python
from jump_explorer import JumpExplorer

jump_explo = JumpExplorer()
```

### plot_images

Randomly samples images from the filtered dataset and displays merged or per-channel images.

Parameters:
- `max_images` (int): Maximum number of images to display. Default: 10.
- `title_metadata` (list[str] | None): Metadata fields used in the title line. Default: `["Source", "Batch", "Plate", "Well", "PlateType"]`.
- `plot_channels` (bool): If `True`, renders each channel plus a merged view. Default: `False`.
- `plot_perturbations` (bool): If `True`, adds a panel with compound or gene information when available. Default: `False`.
- `**metadata_filters`: Keyword filters applied to the underlying dataframe (e.g., `Metadata_Source="source_4"`).

### plot_multiple_images

Plots a grid of merged images with optional titles from filters.

Parameters:
- `num_rows` (int): Number of rows in the grid. Default: 2.
- `num_cols` (int): Number of columns in the grid. Default: 2.
- `plot_title` (bool): If `True`, sets a figure title from the filter values. Default: `True`.
- `**metadata_filters`: Keyword filters applied to the underlying dataframe.

## Class Attributes

These are set when you instantiate `JumpExplorer()`:

- `df`: Combined dataframe with image paths and metadata.
- `channels`: List of image channel column names used to load images.
- `colors`: RGB tuples used to colorize each channel.
- `metadata_columns`: Dict mapping display-friendly names to dataframe columns (e.g., `"Plate"` -> `"Metadata_Plate"`).
- `figsize`: Tuple controlling matplotlib figure size, default `(15, 10)`.

## Data Requirements

The class expects paths to either CSV or Parquet files that contain JUMP image-level metadata and (optionally) plate metadata.

You can override these paths when creating the class:

```python
from pathlib import Path
from jump_explorer import JumpExplorer

images = Path("/path/to/images.parquet")
metadata = Path("/path/to/metadata.csv")

jump_explo = JumpExplorer(images_df_path=images, metadata_path=metadata)
```

## Filtering Examples

```python
# filter by specific metadata fields
jump_explo.plot_images(
    max_images=1,
    title_metadata=[],
    plot_channels=True,
    plot_perturbations=False,
    Metadata_Source="source_10",
    Metadata_Plate="Dest210621-134201",
    Metadata_Site=2,
    Metadata_Well="A07",
)

# plot a grid of images with filters
jump_explo.plot_multiple_images(
    num_rows=3,
    num_cols=4,
    Metadata_Source="source_4",
    Metadata_PlateType="CRISPR",
)
```

## Notebook Example

An example notebook is included at:

- `notebooks/images.ipynb`

Open it with Jupyter or VS Code:

```bash
jupyter notebook notebooks/images.ipynb
```

## License

MIT
