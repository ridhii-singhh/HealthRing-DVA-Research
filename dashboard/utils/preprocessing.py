import numpy as np


# ==========================================
# SCALING
# ==========================================

class StandardScaler:

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        self.mean_ = np.nanmean(X, axis=0)
        self.scale_ = np.nanstd(X, axis=0)

        self.scale_ = np.where(
            self.scale_ == 0, 1, self.scale_
        )

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class MinMaxScaler:

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        self.minimum = np.nanmin(X, axis=0)
        self.maximum = np.nanmax(X, axis=0)

        self.scale = self.maximum - self.minimum

        self.scale = np.where(
            self.scale == 0, 1, self.scale
        )

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.minimum) / self.scale

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class RobustScaler:

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        self.median = np.nanmedian(X, axis=0)

        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)

        self.iqr = q3 - q1

        self.iqr = np.where(
            self.iqr == 0, 1, self.iqr
        )

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.median) / self.iqr

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ==========================================
# MEAN AND MEDIAN IMPUTATION
# ==========================================

class SimpleImputer:

    def __init__(self, strategy="mean"):
        self.strategy = strategy

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        if self.strategy == "median":
            self.statistics_ = np.nanmedian(
                X, axis=0
            )
        else:
            self.statistics_ = np.nanmean(
                X, axis=0
            )

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()

        rows, cols = np.where(np.isnan(X))

        X[rows, cols] = self.statistics_[cols]

        return X


# ==========================================
# KNN IMPUTATION
# ==========================================

class KNNImputer:

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X):
        self.train = np.asarray(
            X, dtype=float
        ).copy()

        self.means = np.nanmean(
            self.train, axis=0
        )

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)

        result = X.copy()

        for i in range(len(X)):

            row = X[i]

            missing = np.isnan(row)
            observed = ~missing

            if not missing.any():
                continue

            if not observed.any():
                result[i, missing] = self.means[missing]
                continue

            for col in np.where(missing)[0]:

                donors = self.train[
                    np.isfinite(self.train[:, col])
                ]

                if len(donors) == 0:
                    result[i, col] = self.means[col]
                    continue

                donor_values = donors[:, observed]

                valid = np.isfinite(donor_values)

                differences = (
                    donor_values - row[observed]
                )

                squared = np.where(
                    valid,
                    differences ** 2,
                    0
                )

                counts = valid.sum(axis=1)

                distances = np.full(
                    len(donors), np.inf
                )

                usable = counts > 0

                distances[usable] = np.sqrt(
                    squared.sum(axis=1)[usable]
                    * X.shape[1]
                    / counts[usable]
                )

                order = np.argsort(distances)

                order = order[
                    np.isfinite(distances[order])
                ]

                nearest = order[:self.n_neighbors]

                if len(nearest) == 0:
                    result[i, col] = self.means[col]
                else:
                    result[i, col] = np.mean(
                        donors[nearest, col]
                    )

        return result


# ==========================================
# GROUP-WISE TRAIN TEST SPLIT
# ==========================================

class GroupShuffleSplit:

    def __init__(
        self,
        n_splits=1,
        test_size=0.2,
        random_state=42
    ):
        self.n_splits = n_splits
        self.test_size = test_size
        self.random_state = random_state

    def split(self, X, y=None, groups=None):

        groups = np.asarray(groups)
        unique_groups = np.unique(groups)

        if len(unique_groups) < 2:
            raise ValueError(
                "At least two participants required."
            )

        rng = np.random.default_rng(
            self.random_state
        )

        for _ in range(self.n_splits):

            shuffled = rng.permutation(
                unique_groups
            )

            n_test = int(np.ceil(
                len(unique_groups) * self.test_size
            ))

            n_test = min(
                n_test, len(unique_groups) - 1
            )

            test_groups = shuffled[:n_test]

            test_mask = np.isin(
                groups, test_groups
            )

            train_indices = np.where(
                ~test_mask
            )[0]

            test_indices = np.where(
                test_mask
            )[0]

            yield train_indices, test_indices


# ==========================================
# DISCRETIZATION
# ==========================================

class KBinsDiscretizer:

    def __init__(
        self,
        n_bins=3,
        encode="ordinal",
        strategy="uniform",
        subsample=None
    ):
        self.n_bins = n_bins
        self.strategy = strategy

    def fit(self, X):

        values = np.asarray(
            X, dtype=float
        ).flatten()

        values = values[np.isfinite(values)]

        minimum = values.min()
        maximum = values.max()

        if minimum == maximum:

            edges = np.array([
                minimum, maximum
            ])

        elif self.strategy == "uniform":

            edges = np.linspace(
                minimum,
                maximum,
                self.n_bins + 1
            )

        elif self.strategy == "quantile":

            edges = np.quantile(
                values,
                np.linspace(
                    0, 1, self.n_bins + 1
                )
            )

        elif self.strategy == "kmeans":

            # One-dimensional K-Means

            initial_edges = np.linspace(
                minimum,
                maximum,
                self.n_bins + 1
            )

            centers = (
                initial_edges[:-1]
                + initial_edges[1:]
            ) / 2

            for _ in range(100):

                distances = np.abs(
                    values[:, None]
                    - centers[None, :]
                )

                labels = np.argmin(
                    distances, axis=1
                )

                new_centers = centers.copy()

                for k in range(len(centers)):

                    cluster = values[
                        labels == k
                    ]

                    if len(cluster):
                        new_centers[k] = cluster.mean()

                if np.allclose(
                    centers, new_centers
                ):
                    centers = new_centers
                    break

                centers = new_centers

            centers = np.sort(
                np.unique(centers)
            )

            boundaries = (
                centers[:-1]
                + centers[1:]
            ) / 2

            edges = np.concatenate([
                [minimum],
                boundaries,
                [maximum]
            ])

        else:
            raise ValueError(
                "Unknown discretization strategy"
            )

        edges = np.unique(edges)

        if len(edges) < 2:
            edges = np.array([
                minimum, maximum
            ])

        self.bin_edges_ = [edges]

        self.n_bins_ = np.array([
            len(edges) - 1
        ])

        return self

    def transform(self, X):

        values = np.asarray(
            X, dtype=float
        ).flatten()

        edges = self.bin_edges_[0]

        labels = np.searchsorted(
            edges[1:-1],
            values,
            side="right"
        )

        return labels.reshape(-1, 1)


# ==========================================
# EVALUATION METRICS
# ==========================================

def mean_absolute_error(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return np.mean(
        np.abs(y_true - y_pred)
    )


def mean_squared_error(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return np.mean(
        (y_true - y_pred) ** 2
    )