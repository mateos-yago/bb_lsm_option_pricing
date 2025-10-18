import numpy as np
from patsy import dmatrix, build_design_matrices
from typing import Optional, Sequence, List

class NaturalSplineBasis:
    """
    Natural cubic spline basis transformer.

    Parameters
    ----------
    n_splines : int
        Target degrees of freedom for the spline (>= 3 for a true natural spline).
        If too small or there are too few unique x values, falls back to linear.
    knots : Optional[Sequence[float]], default=None
        Optional interior knots. If provided, values outside (min(x_fit), max(x_fit))
        are ignored. If after filtering there are no interior knots, df-based spec is used.
    include_intercept : bool, default=True
        Whether to prepend an intercept column of ones.

    Attributes
    ----------
    design_info_ : Optional[patsy.DesignInfo]
        Patsy design info describing the learned spline basis. None if linear fallback.
    used_linear_fallback_ : bool
        Whether the transformer fell back to a linear basis.
    df_used_ : int
        Degrees of freedom actually used (for spline case).
    n_features_in_ : int
        Always 1 (this transformer handles a single 1D feature).
    n_features_out_ : int
        Number of output features including intercept if included.
    feature_names_out_ : List[str]
        Names for output columns.
    x_min_ : float
        Min of x seen at fit (useful for sanity checks/debugging).
    x_max_ : float
        Max of x seen at fit.
    """

    def __init__(self, n_splines: int, knots: Optional[Sequence[float]] = None, include_intercept: bool = True):
        self.n_splines = int(n_splines)
        self.knots = None if knots is None else np.asarray(list(knots), dtype=float)
        self.include_intercept = bool(include_intercept)

        # Fitted attributes initialized later
        self.design_info_ = None
        self.used_linear_fallback_ = True
        self.df_used_ = None
        self.n_features_in_ = 1
        self.n_features_out_ = None
        self.feature_names_out_ = None
        self.x_min_ = None
        self.x_max_ = None

    # ---------- private helpers ----------

    @staticmethod
    def _safe_1d_float(x):
        x = np.asarray(x)
        if x.ndim != 1:
            x = x.ravel()
        return x.astype(np.float64, copy=False)

    # ---------- core API ----------

    def fit(self, x_fit: Sequence[float], y=None):
        """
        Learn the spline basis from x_fit (and store design_info if using splines).
        y is ignored; included for sklearn compatibility.
        """
        x_fit = self._safe_1d_float(x_fit)
        n = x_fit.shape[0]
        uniq = np.unique(x_fit).size
        self.x_min_, self.x_max_ = float(np.min(x_fit)), float(np.max(x_fit))

        # Natural cubic spline is meaningful/stable with df >= 3.
        min_df = 3
        use_linear = (uniq <= 2) or (self.n_splines < min_df)
        self.used_linear_fallback_ = bool(use_linear)

        if use_linear:
            # Linear: [intercept?, x]
            p = 1 + int(self.include_intercept)
            self.n_features_out_ = p
            self.feature_names_out_ = (["Intercept"] if self.include_intercept else []) + ["x"]
            self.design_info_ = None
            self.df_used_ = 1
            return self

        # Spline case: pick safe df not exceeding uniq-1
        df_safe = int(max(min_df, min(self.n_splines, uniq - 1)))
        self.df_used_ = df_safe

        # Handle optional knots: keep only interior knots within (min, max)
        if self.knots is None:
            dm = dmatrix(f"0 + cr(x, df={df_safe})", {"x": x_fit}, return_type="dataframe")
        else:
            k = np.sort(self.knots[(self.knots > self.x_min_) & (self.knots < self.x_max_)])
            if k.size == 0:
                dm = dmatrix(f"0 + cr(x, df={df_safe})", {"x": x_fit}, return_type="dataframe")
            else:
                dm = dmatrix("0 + cr(x, knots=knots)", {"x": x_fit, "knots": k}, return_type="dataframe")

        self.design_info_ = dm.design_info
        # Number of spline columns:
        spline_cols = len(self.design_info_.column_names)
        self.n_features_out_ = spline_cols + (1 if self.include_intercept else 0)
        self.feature_names_out_ = (["Intercept"] if self.include_intercept else []) + list(self.design_info_.column_names)
        return self

    def transform(self, x_new: Sequence[float]) -> np.ndarray:
        """
        Transform new x using the learned basis.
        Returns an array of shape (n_samples, n_features_out_).
        """
        if self.n_features_out_ is None:
            raise RuntimeError("This NaturalSplineBasis instance is not fitted yet. Call `fit` first.")

        x_new = self._safe_1d_float(x_new)
        n = x_new.shape[0]

        if self.used_linear_fallback_:
            X = x_new[:, None]  # column vector
            if self.include_intercept:
                X = np.column_stack([np.ones(n), X])
            return X

        # Rebuild with stored design_info_
        [dm_new] = build_design_matrices([self.design_info_], {"x": x_new})
        X_spline = np.asarray(dm_new, dtype=np.float64)
        if self.include_intercept:
            X = np.column_stack([np.ones((n, 1)), X_spline])
        else:
            X = X_spline
        return X

    def fit_transform(self, x_fit: Sequence[float], y=None) -> np.ndarray:
        """
        Convenience method: fit on x_fit and return the transformed design matrix.
        """
        return self.fit(x_fit, y).transform(x_fit)

