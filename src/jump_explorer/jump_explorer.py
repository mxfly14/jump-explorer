from pathlib import Path
import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Draw

from jump_explorer.base_explorer import BaseImageExplorer


class JumpExplorer(BaseImageExplorer):
    """
    Class to explore and visualize images from the JUMP cell painting dataset.
    """

    def __init__(
        self,
        images_df_path: Path | None = None,
        metadata_path: Path | None = None,
        add_jump_metadata: bool | None = True,
    ) -> None:

        if images_df_path is None:
            images_df_path = Path("/projects/cpjump1/jump/load_data/final")
        if metadata_path is None:
            metadata_path = Path(
                "/projects/cpjump1/jump/metadata/complete_metadata.csv"
            )
        if add_jump_metadata:
            self.df = self._load_and_merge_data(images_df_path, metadata_path)
        else:
            self.df = self._load_path(images_df_path)
        self.channels = [
            "FileName_OrigAGP",
            "FileName_OrigDNA",
            "FileName_OrigER",
            "FileName_OrigMito",
            "FileName_OrigRNA",
        ]
        self.colors = [
            (1, 0, 0),  # Red for Actin, golgi, P
            (0, 0, 1),  # Blue for DNA
            (0, 1, 0),  # Green for Endoplasmic Reticulum
            (1, 0, 1),  # Magenta for Mitochondries
            (1, 1, 0),  # Yellow for RNA
        ]
        self.metadata_columns = self._create_metadata_dict(self.df)

        self.figsize = (15, 10)

        super().__init__(
            df=self.df,
            metadata_columns=self.metadata_columns,
            default_title_metadata=["Source", "Batch", "Plate", "Well", "PlateType"],
            image_label="images",
        )

    @staticmethod
    def _create_metadata_dict(df: pd.DataFrame) -> dict:
        return {
            col[len("Metadata_") :]: col
            for col in df.columns
            if col.startswith("Metadata_")
        }

    @staticmethod
    def _load_path(path: Path) -> pd.DataFrame:
        if not isinstance(path, Path):
            raise TypeError("Path should be a pathlib Path to a CSV/Parquet file.")
        if path.suffix == ".csv":
            return pd.read_csv(path, low_memory=False)
        elif path.suffix == ".parquet" or path.suffix == "":
            return pd.read_parquet(path)
        else:
            raise ValueError(
                "Unsupported file format. Please provide a CSV or Parquet file."
            )

    def _load_and_merge_data(
        self, image_folder: Path, metadata_folder: Path
    ) -> pd.DataFrame:
        images_df = self._load_path(image_folder)
        metadata_df = self._load_path(metadata_folder)
        images_df["Metadata_Batch"] = images_df["Metadata_Batch"].astype(str)
        metadata_df["Metadata_Batch"] = metadata_df["Metadata_Batch"].astype(str)
        merged_df = pd.merge(
            images_df,
            metadata_df,
            on=["Metadata_Source", "Metadata_Batch", "Metadata_Plate", "Metadata_Well"],
        )
        if len(merged_df) != len(images_df):
            raise ValueError(
                "Merge of images and metadata went wrong. Please check paths"
            )
        return merged_df

    @staticmethod
    def _load_image(path: Path) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        return np.array(img) / 255.0

    def _merge_channels(self, imgs_paths: np.ndarray) -> np.ndarray:
        imgs = [self._load_image(Path(path)) for path in imgs_paths]
        normalized_images = [img / img.max() for img in imgs]
        merged_image = np.zeros((*imgs[0].shape, 3))
        for i, image in enumerate(normalized_images):
            for c in range(3):
                merged_image[:, :, c] = np.maximum(
                    merged_image[:, :, c], image * self.colors[i][c]
                )
        return np.clip(merged_image, 0, 1)

    def _plot_perturbation(self, idx: int, axs) -> None:
        plate_type = self.df.loc[idx, "Metadata_PlateType"]

        if plate_type in ["COMPOUND", "TARGET1", "TARGET2"]:
            inchi = self.df.loc[idx, "Metadata_InChI"]
            if pd.notna(inchi):
                mol = Chem.MolFromInchi(inchi)
                if mol:
                    mol_image = Draw.MolToImage(mol, size=(300, 300))
                    axs[-1].imshow(mol_image)
                    axs[-1].set_title("Molecule")
                    axs[-1].axis("off")
        elif plate_type == "ORF":
            symbol = self.df.loc[idx, "Metadata_Symbol_x"]
            gene_id = self.df.loc[idx, "Metadata_NCBI_Gene_ID_x"]
            text = f"ORF\nSymbol: {symbol}\nNCBI Gene ID: {gene_id}"
            axs[-1].text(
                0.5, 0.5, text, ha="center", va="center", wrap=True, fontsize=25
            )
            axs[-1].set_title("Gene Information")
            axs[-1].axis("off")
        elif plate_type == "CRISPR":
            symbol = self.df.loc[idx, "Metadata_Symbol_y"]
            gene_id = self.df.loc[idx, "Metadata_NCBI_Gene_ID_y"]
            text = f"CRISPR\nSymbol: {symbol}\nNCBI Gene ID: {gene_id}"
            axs[-1].text(
                0.5, 0.5, text, ha="center", va="center", wrap=True, fontsize=25
            )
            axs[-1].set_title("Gene Information")
            axs[-1].axis("off")

    def _plot_single_image(
        self, idx: int, axs, plot_channels: bool, plot_perturbations: bool, title: str
    ) -> None:
        if plot_channels:
            for i, channel in enumerate(self.channels):
                row, col = divmod(i, 3)
                image = self._load_image(Path(self.df.loc[idx, channel]))
                colored_image = np.stack([image] * 3, axis=-1)
                axs[row, col].imshow(colored_image)
                axs[row, col].set_title(channel.split("_")[1])
                axs[row, col].axis("off")
            row, col = divmod(len(self.channels), 3)
            merged_image = self._merge_channels(self.df.loc[idx, self.channels].values)
            axs[row, col].imshow(merged_image)
            axs[row, col].set_title("Merged Channels")
            axs[row, col].axis("off")
        else:
            merged_image = self._merge_channels(self.df.loc[idx, self.channels].values)
            axs[0].imshow(merged_image)
            axs[0].axis("off")
            axs[0].set_title(title)
        if plot_perturbations:
            self._plot_perturbation(idx, axs)

    def _setup_plot(self, plot_channels: bool, plot_perturbations: bool):
        if plot_channels:
            fig, axs = plt.subplots(2, 3, figsize=self.figsize)
        else:
            fig, axs = plt.subplots(
                1, 2 if plot_perturbations else 1, figsize=self.figsize
            )
        if not isinstance(axs, np.ndarray):
            axs = np.array([axs])
        return fig, axs

    @staticmethod
    def _print_counts(df: pd.DataFrame) -> None:
        unique_plate_well = df[["Metadata_Plate", "Metadata_Well"]].drop_duplicates()
        unique_wells = unique_plate_well.shape[0]
        unique_plates = df["Metadata_Plate"].nunique()
        unique_batches = df["Metadata_Batch"].nunique()
        unique_sources = df["Metadata_Source"].nunique()

        print(f"Number of images: {len(df)}")
        print(
            f"Wells: {unique_wells}, Plates: {unique_plates}, Batches: {unique_batches}, Sources: {unique_sources}"  # noqa: E501
        )

    def plot_images(
        self,
        max_images: int = 10,
        title_metadata: list[str] | None = None,
        plot_channels: bool = False,
        plot_perturbations: bool = False,
        save_path: str | Path | None = None,
        **metadata_filters,
    ) -> None:

        if title_metadata is None:
            title_metadata = ["Source", "Batch", "Plate", "Well", "PlateType"]
        filtered_df = self.df
        for key, value in metadata_filters.items():
            filtered_df = filtered_df[filtered_df[key] == value]

        self._print_counts(filtered_df)

        indices = filtered_df.index.to_numpy()
        np.random.shuffle(indices)

        count = 0
        for idx in indices:
            if count >= max_images:
                break
            title = self._generate_plot_title(idx, title_metadata)
            fig, axs = self._setup_plot(plot_channels, plot_perturbations)
            self._plot_single_image(idx, axs, plot_channels, plot_perturbations, title)
            if plot_channels:
                fig.suptitle(title)
            fig.tight_layout()
            self._save_figure(fig, save_path)
            plt.show()
            count += 1

    def plot_multiple_images(
        self,
        num_rows: int = 2,
        num_cols: int = 2,
        plot_title: bool = True,
        save_path: str | Path | None = None,
        **metadata_filters,
    ) -> None:
        """
        Plot multiple merged channel images in an n by n grid.

        Parameters:
        - n (int): Number of rows and columns in the grid.
        - plot_title (bool): Whether to plot the title of the figure.
        - save_path (str | Path | None): Optional output path for saving the figure.
        - metadata_filters: Metadata filters for selecting specific images.
        """
        # Filter the DataFrame according to the metadata filters provided
        filtered_df = self.df
        for key, values in metadata_filters.items():
            if key in filtered_df.columns:
                if isinstance(values, list):
                    filtered_df = filtered_df[filtered_df[key].isin(values)]
                else:
                    filtered_df = filtered_df[filtered_df[key] == values]

        # Randomize and get indices to plot
        indices = filtered_df.index.to_numpy()
        np.random.shuffle(indices)
        indices = indices[: min(num_rows * num_cols, len(indices))]

        # Calculate the number of rows and columns needed
        total_images = len(indices)

        # Setup figure and axes
        figsize = (num_cols * 4, num_rows * 4)
        fig, axs = plt.subplots(num_rows, num_cols, figsize=figsize)
        axs = axs.flatten()  # Flatten the axis for easy iteration

        count = 0
        for i, ax in enumerate(axs):
            if count >= total_images:
                ax.axis("off")
                continue

            idx = indices[count]

            # Load merged channel image and display it
            merged_image = self._merge_channels(self.df.loc[idx, self.channels].values)
            ax.imshow(merged_image)
            ax.axis("off")

            # Set title based on metadata filters
            title = " | ".join(
                f"{key}: {self.df.loc[idx, self.metadata_columns[key]]}"
                for key in metadata_filters.keys()
                if key in self.metadata_columns
            )
            ax.set_title(title, fontsize=10)

            count += 1

        # Set figure title based on metadata filters if plot_title is True
        if plot_title:
            figure_title = " | ".join(
                f"{key}: {value}" for key, value in metadata_filters.items()
            )
            fig.suptitle(figure_title, fontsize=16)
        fig.tight_layout()
        self._save_figure(fig, save_path)
        plt.show()
