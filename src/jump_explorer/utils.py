import numpy as np
from scipy import stats


def convert_row_to_number(row: str) -> int:
    """Convert an Excel-style row label to a row number.

    Args:
        row (str): The Excel-style row label.

    Returns:
        int: The corresponding row number.
    """
    if len(row) == 1:
        return ord(row) - ord("A") + 1
    return (ord(row[0]) - ord("A") + 1) * 26 + (ord(row[1]) - ord("A") + 1)


def test_distributions(
    column_index: int,
    continuous_distributions: list,
    embeddings: np.ndarray,
):
    """
    continuous_distributions : list of Scipy distributions.
    see: https://docs.scipy.org/doc/scipy/reference/stats.html
    """

    dist_results = {}
    data = embeddings[:, column_index]

    if len(data) == 0:
        print(f"Warning: Empty data for column Feature_{column_index}")
        return dist_results

    for dist_name in continuous_distributions:
        try:
            dist = getattr(stats, dist_name)
            params = dist.fit(data)
            _, p_value = stats.kstest(data, dist_name, args=params)
            follows_dist = p_value >= 0.05
            dist_results[f"{dist_name}_p_value"] = p_value
            dist_results[f"follows_{dist_name}"] = follows_dist
        except Exception as e:
            dist_results[f"{dist_name}_error"] = str(e)

    return dist_results
