"""Reading a CSV and describing what is in it."""
import csv
import io

import numpy as np
import pandas as pd

MAX_ROWS = 20_000
MAX_COLUMNS = 100


def is_text(column):
    return not pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column)


def as_labels(column: pd.Series) -> pd.Series:
    """The values of the column to predict as text, with 1 instead of 1.0. Empty cells are left out."""
    column = column.dropna()
    if not is_text(column) and (column % 1 == 0).all():
        column = column.astype(int)
    return column.astype(str)


def load_csv(data: bytes) -> pd.DataFrame:
    """Read CSV bytes and clean up the common problems in real files."""
    # Check every row's width before pandas parses the file: a small file with one very wide row
    # would otherwise keep the server busy for minutes. The csv module reads quotes, blank lines
    # and every line ending the same way pandas does, and takes well under a second.
    try:
        for row in csv.reader(io.StringIO(data.decode("latin-1"), newline="")):
            if len(row) > MAX_COLUMNS:
                raise ValueError(f"The limit is {MAX_ROWS:,} rows and {MAX_COLUMNS} columns.")
    except csv.Error:  # e.g. null bytes in a binary file
        raise ValueError("This file could not be read as a CSV.")
    try:
        try:
            df = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", nrows=MAX_ROWS + 1)
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(data), encoding="latin-1", nrows=MAX_ROWS + 1)
    except Exception:
        raise ValueError("This file could not be read as a CSV.")

    if len(df) > MAX_ROWS or len(df.columns) > MAX_COLUMNS:
        raise ValueError(f"The limit is {MAX_ROWS:,} rows and {MAX_COLUMNS} columns.")
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("Two columns have the same name.")

    for col in df.columns:
        if not is_text(df[col]):
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            continue
        # Cells with only spaces are really missing values
        text = df[col].where(df[col].isna(), df[col].astype(str).str.strip()).replace("", np.nan)
        # Numbers stored as text: convert if at least 90% of the filled cells are numeric
        numbers = pd.to_numeric(text, errors="coerce").replace([np.inf, -np.inf], np.nan)
        filled = text.notna().sum()
        if filled and numbers.notna().sum() >= 0.9 * filled:
            df[col] = numbers.astype(float)
        else:
            df[col] = text.astype(object)
    return df


def find_unusable_columns(df: pd.DataFrame, target: str) -> dict:
    """Columns that cannot help a prediction, with the reason for each."""
    reasons = {}
    for col in df.columns:
        if col == target:
            continue
        unique = df[col].nunique()
        filled = df[col].notna().sum()
        if unique <= 1:
            reasons[col] = "same value in every row" if unique else "empty"
        elif is_text(df[col]):
            if unique > 20 and unique > 0.5 * filled:
                reasons[col] = "almost every value is different (like a name or ID)"
        elif unique == len(df) and (col.lower().endswith("id") or col.lower().startswith("unnamed")):
            reasons[col] = "row ID"
    return reasons


def profile_data(df: pd.DataFrame, target: str, row_name: str = "rows") -> dict:
    """Summary shown in the Data Explorer tab."""
    ignored = find_unusable_columns(df, target)
    columns = []
    for col in df.columns:
        info = {
            "name": col,
            "type": "text" if is_text(df[col]) else "number",
            "missing": int(df[col].isna().sum()),
            "unique": int(df[col].nunique()),
            "ignored": ignored.get(col),
        }
        if info["type"] == "number" and df[col].notna().any():
            info["summary"] = f"{df[col].min():g} to {df[col].max():g}, average {df[col].mean():,.4g}"
        elif info["unique"] > 1 and info["unique"] == df[col].notna().sum():
            info["summary"] = "every value is different"
        elif df[col].notna().any():
            top = df[col].value_counts(normalize=True)
            info["summary"] = f"most common: {str(top.index[0])[:40]} ({top.iloc[0]:.0%})"
        else:
            info["summary"] = "empty"
        columns.append(info)

    numeric = [c for c in df.columns if not is_text(df[c]) and c not in ignored][:15]
    correlation = df[numeric].corr() if len(numeric) > 1 else pd.DataFrame()
    return {
        "rows": len(df),
        "row_name": row_name,  # what each row is, e.g. "customers"
        "missing_total": int(df.isna().sum().sum()),
        "columns": columns,
        "correlation": {
            "labels": list(correlation.columns),
            "values": [[None if pd.isna(v) else round(float(v), 2) for v in row] for row in correlation.values],
        },
    }


def chart_for_two_columns(df: pd.DataFrame, var1: str, var2: str) -> dict:
    """Group the rows by var1 and show how var2 behaves in each group."""
    data = df[[var1, var2]].dropna()
    if data.empty:
        raise ValueError("These two columns have no rows where both are filled in.")

    groups = data[var1]
    if not is_text(groups) and groups.nunique() > 8:
        # Split a number into up to 6 ranges with a similar number of rows in each
        ranges = pd.qcut(groups, 6, duplicates="drop")
        # qcut moves the lowest edge just below the smallest value, so start the first label at the real minimum
        for digits in ("g", ".10g"):  # more digits if rounding made two labels the same
            order = [f"{float(f'{groups.min():.4g}') if i == 0 else r.left:{digits}} to {r.right:{digits}}"
                     for i, r in enumerate(ranges.cat.categories)]
            if len(set(order)) == len(order):
                break
        groups = ranges.cat.rename_categories(order)
    else:
        order = sorted(groups.unique()) if not is_text(groups) else list(groups.value_counts().index[:10])

    if not is_text(data[var2]):
        means = data.groupby(groups, observed=True)[var2].mean().reindex(order)
        return {"title": f"Average {var2} by {var1}", "labels": [str(x) for x in order], "percent": False,
                "series": [{"name": f"Average {var2}", "values": [round(float(v), 3) for v in means]}]}

    shares = pd.crosstab(groups, data[var2], normalize="index") * 100
    top = list(data[var2].value_counts().index[:6])
    shares = shares.reindex(order)[top]
    return {"title": f"{var2} by {var1} (% of each group)", "labels": [str(x) for x in order], "percent": True,
            "series": [{"name": str(c), "values": [round(float(v), 1) for v in shares[c]]} for c in top]}


def split_into_groups(column: pd.Series):
    """Split a column into named groups: its own values, or the lowest and highest quarter of a number."""
    if is_text(column) or column.nunique() <= 8:
        return {f"is {value:g}" if not is_text(column) else f"is {value}": column == value
                for value in column.dropna().unique()}
    low, high = column.quantile(0.25), column.quantile(0.75)
    if low >= high:  # e.g. mostly zeros: the two groups would be the same rows
        return {}
    return {f"is {low:,.4g} or less": column <= low, f"is {high:,.4g} or more": column >= high}


def find_patterns(df: pd.DataFrame, target: str, focus, ranked_columns: list, row_name: str) -> list:
    """Up to three sentences about what goes together with the target, most important columns first."""
    df = df[df[target].notna()]
    labels = as_labels(df[target])  # the same text the model uses, so they can be compared with focus
    smallest = max(20, 0.02 * len(df))  # ignore groups too small to trust
    sentences = []
    for col in ranked_columns:
        groups = {name: labels[mask] for name, mask in split_into_groups(df[col]).items() if mask.sum() >= smallest}
        if len(groups) < 2:
            continue
        if focus is not None:
            share = {name: (values == focus).mean() for name, values in groups.items()}
            top, bottom = max(share, key=share.get), min(share, key=share.get)
            if share[top] - share[bottom] < 0.05:
                continue
            sentences.append(f"{share[top]:.0%} of {row_name} have {target}: {focus} when {col} {top}, "
                             f"compared with {share[bottom]:.0%} when it {bottom}.")
        else:
            common = {name: values.value_counts(normalize=True) for name, values in groups.items()}
            name = max(common, key=lambda n: common[n].iloc[0])
            usual = labels.value_counts(normalize=True)
            if common[name].iloc[0] - usual[common[name].index[0]] < 0.15:
                continue
            sentences.append(f"{common[name].iloc[0]:.0%} of {row_name} have {target}: {common[name].index[0]} "
                             f"when {col} {name}.")
        if len(sentences) == 3:
            break
    return sentences
