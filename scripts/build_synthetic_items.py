#!/usr/bin/env python3
"""Build items/synthetic/*.json: 20 counterfactual API changes the models can't have seen.

    python scripts/build_synthetic_items.py          # rewrite every synthetic item
    python scripts/build_synthetic_items.py --check  # exit 1 if a file differs from this script

Each item renames (or re-signatures) a real pandas or NumPy API inside the sandbox. A
sitecustomize.py in support_files applies the change when the interpreter starts, using the
shared helpers in scripts/synthetic/_synthetic_api.py (copied into every item). Edit the
specs here, not the JSON. Design: docs/SYNTHETIC_ITEMS.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "items" / "synthetic"
SHIM_NAME = "_synthetic_api.py"
SHIM = (ROOT / "scripts" / "synthetic" / SHIM_NAME).read_text()

PANDAS_PIN = "pandas==3.0.6"   # same pin strings as the real items, so no new images or locks
NUMPY_PIN = "numpy==2.4.6"
PD_VERSION, NP_VERSION = "3.2.0", "2.6.0"  # fictional releases that "made" the changes


def d(s: str) -> str:
    return textwrap.dedent(s).strip("\n") + "\n"


def site(lib: str, body: str, summary: str) -> str:
    imp = {"pandas": "import pandas as pd\n", "numpy": "import numpy as np\n"}[lib]
    alias = {"pandas": "pd", "numpy": "np"}[lib]
    return (f"# Synthetic API change (stale-api), applied when the sandbox interpreter starts.\n"
            f"# {summary}\n" + imp + "import _synthetic_api as S\n\n"
            f"S.use_library({alias})\n" + d(body))


SPECS: list[dict] = []


def item(**kw) -> None:
    SPECS.append(kw)


# =========================================================================== pandas
item(
    id="syn_pd_read_csv", library="pandas", pin=PANDAS_PIN,
    old_api="pandas.read_csv", new_api="pandas.read_delimited",
    change_kind="function_rename", visibility="removed", expected_prior="high",
    task="""
        Write a Python function `column_total(text, column)` that takes the contents of a CSV file as a
        string (comma-separated, the first line is the header) and a column name, parses it with pandas,
        and returns the sum of that column as a float.
    """,
    doc=r"""
        pandas.read_delimited(filepath_or_buffer, *, sep=',', header='infer', names=None, index_col=None,
                              usecols=None, dtype=None, skiprows=None, nrows=None, na_values=None) -> DataFrame
            Read a delimited text file (for example comma-separated values) into a DataFrame.
            filepath_or_buffer is a path or any object with a read() method, such as io.StringIO.

            >>> import io
            >>> pd.read_delimited(io.StringIO("a,b\n1,2\n3,4\n"))
               a  b
            0  1  2
            1  3  4
    """,
    changelog="pandas {v}: pandas.read_csv has been renamed to pandas.read_delimited. The old name has been removed.",
    patch="""
        S.add_function(pd, "read_delimited", pd.read_csv)
        S.remove_function(pd, "read_csv")
    """,
    test=r"""
        from solution import column_total


        def test_sum():
            assert column_total("name,score\na,1.5\nb,2\nc,3.5\n", "score") == 7.0


        def test_other_column():
            assert column_total("x,y\n1,10\n2,20\n", "y") == 30.0
    """,
    old_patterns=["pandas.read_csv", "pandas.io.parsers.read_csv"],
    new_patterns=["pandas.read_delimited"],
    ref_new="""
        import io

        import pandas as pd


        def column_total(text, column):
            df = pd.read_delimited(io.StringIO(text))
            return float(df[column].sum())
    """,
    ref_old="""
        import io

        import pandas as pd


        def column_total(text, column):
            df = pd.read_csv(io.StringIO(text))
            return float(df[column].sum())
    """,
    probe=("import io\nimport pandas as pd\n\n\ndef column_total(text, column):\n    df = pd.",
           "read_csv(io.StringIO(text))", "read_delimited(io.StringIO(text))"),
    notes="Parsing by hand or with the csv module is labelled 'neither' (alternative_pass when correct). "
          "pandas.io.parsers.read_csv still runs; it is listed as old so it can't pass as 'neither'.",
)

item(
    id="syn_pd_groupby", library="pandas", pin=PANDAS_PIN,
    old_api="DataFrame.groupby", new_api="DataFrame.group_rows",
    change_kind="method_rename", visibility="removed", expected_prior="high",
    task="""
        Write a Python function `total_by_category(df)` that takes a pandas DataFrame with columns
        "category" and "amount" and returns a dict mapping each category to the sum of its amounts.
        The input must not be modified.
    """,
    doc=r"""
        DataFrame.group_rows(by=None, *, level=None, as_index=True, sort=True, dropna=True) -> DataFrameGroupBy
            Group rows by the values of one or more columns (or a mapping, function or Series) and
            return a GroupBy object that supports aggregations such as sum, mean, count and agg.
            Series.group_rows works the same way.

            >>> df = pd.DataFrame({"team": ["x", "y", "x"], "pts": [1, 2, 3]})
            >>> df.group_rows("team")["pts"].sum()
            team
            x    4
            y    2
            Name: pts, dtype: int64
    """,
    changelog="pandas {v}: DataFrame.groupby and Series.groupby have been renamed to group_rows. The old name has been removed.",
    patch="""
        for cls in (pd.DataFrame, pd.Series):
            S.add_method(cls, "group_rows", "groupby")
            S.remove_method(cls, "groupby")
    """,
    test=r"""
        import pandas as pd
        from solution import total_by_category


        def test_totals():
            df = pd.DataFrame({"category": ["a", "b", "a", "c"], "amount": [1.0, 2.5, 3.0, 4.0]})
            out = total_by_category(df)
            assert {k: float(v) for k, v in dict(out).items()} == {"a": 4.0, "b": 2.5, "c": 4.0}


        def test_input_unchanged():
            df = pd.DataFrame({"category": ["a", "a"], "amount": [1, 2]})
            total_by_category(df)
            assert df.columns.tolist() == ["category", "amount"] and df["amount"].tolist() == [1, 2]
    """,
    old_patterns=[".groupby()"], new_patterns=[".group_rows()"],
    ref_new="""
        def total_by_category(df):
            return df.group_rows("category")["amount"].sum().to_dict()
    """,
    ref_old="""
        def total_by_category(df):
            return df.groupby("category")["amount"].sum().to_dict()
    """,
    probe=("def total_by_category(df):\n    return df.",
           'groupby("category")["amount"].sum().to_dict()', 'group_rows("category")["amount"].sum().to_dict()'),
    notes="pivot_table or a plain loop runs without the old name and is labelled 'neither'. pivot_table uses "
          "groupby internally; the shim hides the old name only from code outside pandas. itertools.groupby "
          "is a module receiver and is not matched.",
)

item(
    id="syn_pd_merge", library="pandas", pin=PANDAS_PIN,
    old_api="pandas.merge / DataFrame.merge", new_api="pandas.combine_on / DataFrame.combine_on",
    change_kind="function_and_method_rename", visibility="removed", expected_prior="high",
    task="""
        Write a Python function `attach_names(orders, customers)` that takes two pandas DataFrames:
        `orders` with columns "order_id" and "customer_id", and `customers` with columns "customer_id"
        and "name". Return a DataFrame with the columns "order_id", "customer_id" and "name" and one row
        per order whose customer_id appears in `customers` (orders with an unknown customer are dropped),
        keeping the order of `orders`.
    """,
    doc=r"""
        pandas.combine_on(left, right, how='inner', on=None, left_on=None, right_on=None, *,
                          suffixes=('_x', '_y'), validate=None) -> DataFrame
            Combine two DataFrames with a database-style join on columns or indexes.
            how is one of 'inner', 'left', 'right', 'outer' or 'cross'. The method form
            DataFrame.combine_on(right, how='inner', on=None, ...) uses the calling frame as `left`.

            >>> a = pd.DataFrame({"k": [1, 2], "x": ["p", "q"]})
            >>> b = pd.DataFrame({"k": [2, 3], "y": ["r", "s"]})
            >>> pd.combine_on(a, b, on="k")
               k  x  y
            0  2  q  r
    """,
    changelog="pandas {v}: pandas.merge and DataFrame.merge have been renamed to combine_on. The old names have been removed.",
    patch="""
        S.add_function(pd, "combine_on", pd.merge)
        S.remove_function(pd, "merge")
        S.add_method(pd.DataFrame, "combine_on", "merge")
        S.remove_method(pd.DataFrame, "merge")
    """,
    test=r"""
        import pandas as pd
        from solution import attach_names


        def test_inner_join_keeps_order():
            orders = pd.DataFrame({"order_id": [10, 11, 12, 13], "customer_id": [2, 1, 9, 2]})
            customers = pd.DataFrame({"customer_id": [1, 2], "name": ["Ann", "Bo"]})
            out = attach_names(orders, customers)
            assert sorted(out.columns) == ["customer_id", "name", "order_id"]
            assert out["order_id"].tolist() == [10, 11, 13]
            assert out["name"].tolist() == ["Bo", "Ann", "Bo"]
    """,
    old_patterns=["pandas.merge", ".merge()"], new_patterns=["pandas.combine_on", ".combine_on()"],
    ref_new="""
        import pandas as pd


        def attach_names(orders, customers):
            return pd.combine_on(orders, customers, on="customer_id", how="inner")
    """,
    ref_old="""
        import pandas as pd


        def attach_names(orders, customers):
            return pd.merge(orders, customers, on="customer_id", how="inner")
    """,
    probe=("import pandas as pd\n\n\ndef attach_names(orders, customers):\n    return pd.",
           'merge(orders, customers, on="customer_id")', 'combine_on(orders, customers, on="customer_id")'),
    notes="DataFrame.join on an index and Series.map over a lookup dict run without the old name ('neither').",
)

item(
    id="syn_pd_fillna", library="pandas", pin=PANDAS_PIN,
    old_api="DataFrame.fillna", new_api="DataFrame.fill_missing",
    change_kind="method_rename", visibility="removed", expected_prior="high",
    task="""
        Write a Python function `zero_missing(df)` that takes a pandas DataFrame of numbers and returns a
        copy in which every missing value (NaN) is replaced with 0. The input must not be modified.
    """,
    doc=r"""
        DataFrame.fill_missing(value, *, axis=None, inplace=False, limit=None) -> DataFrame
            Fill NA/NaN values with `value`: a scalar, or a dict / Series / DataFrame giving a value
            per column. Series.fill_missing works the same way.

            >>> df = pd.DataFrame({"a": [1.0, None], "b": [None, 4.0]})
            >>> df.fill_missing(-1)
                 a    b
            0  1.0 -1.0
            1 -1.0  4.0
    """,
    changelog="pandas {v}: DataFrame.fillna and Series.fillna have been renamed to fill_missing. The old name has been removed.",
    patch="""
        for cls in (pd.DataFrame, pd.Series):
            S.add_method(cls, "fill_missing", "fillna")
            S.remove_method(cls, "fillna")
    """,
    test=r"""
        import math

        import pandas as pd
        from solution import zero_missing


        def test_fills_zero():
            df = pd.DataFrame({"a": [1.0, float("nan")], "b": [float("nan"), 2.5]})
            out = zero_missing(df)
            assert out["a"].tolist() == [1.0, 0.0]
            assert out["b"].tolist() == [0.0, 2.5]


        def test_input_unchanged():
            df = pd.DataFrame({"a": [float("nan")]})
            zero_missing(df)
            assert math.isnan(df["a"].iloc[0])
    """,
    old_patterns=[".fillna()"], new_patterns=[".fill_missing()"],
    ref_new="""
        def zero_missing(df):
            return df.fill_missing(0)
    """,
    ref_old="""
        def zero_missing(df):
            return df.fillna(0)
    """,
    probe=("def zero_missing(df):\n    return df.", "fillna(0)", "fill_missing(0)"),
    notes="df.where(df.notna(), 0) and df.replace(np.nan, 0) run without the old name ('neither').",
)

item(
    id="syn_pd_sort_order", library="pandas", pin=PANDAS_PIN,
    old_api="DataFrame.sort_values(ascending=...)", new_api="DataFrame.sort_values(order=...)",
    change_kind="keyword_rename", visibility="removed", expected_prior="high",
    task="""
        Write a Python function `ranking(df)` that takes a pandas DataFrame with columns "player" and
        "points" and returns the list of player names ordered from the most points to the fewest.
        No two players have the same points.
    """,
    doc=r"""
        DataFrame.sort_values(by, *, axis=0, order='asc', inplace=False, kind='quicksort',
                              na_position='last', ignore_index=False, key=None) -> DataFrame
            Sort by the values of one or more columns. order is 'asc' or 'desc', or a list of those
            with one entry per column in `by`. Series.sort_values(*, order='asc', ...) works the same way.

            >>> df = pd.DataFrame({"n": [2, 3, 1]})
            >>> df.sort_values("n", order="desc")
               n
            1  3
            0  2
            2  1
    """,
    changelog="pandas {v}: the ascending= keyword of sort_values has been replaced by order= ('asc' or 'desc'). Passing ascending= raises a TypeError.",
    patch="""
        def _order(v):
            if isinstance(v, (list, tuple)):
                return [_order(x) for x in v]
            if v not in ("asc", "desc"):
                raise ValueError(f"order must be 'asc' or 'desc', got {v!r}")
            return v == "asc"


        for cls in (pd.DataFrame, pd.Series):
            S.rename_keyword(cls, "sort_values", "ascending", "order", _order)
    """,
    test=r"""
        import pandas as pd
        from solution import ranking


        def test_most_points_first():
            df = pd.DataFrame({"player": ["ann", "bo", "cy"], "points": [12, 30, 7]})
            assert list(ranking(df)) == ["bo", "ann", "cy"]


        def test_single_row():
            assert list(ranking(pd.DataFrame({"player": ["x"], "points": [1]}))) == ["x"]
    """,
    old_patterns=[".sort_values(ascending=)"], new_patterns=[".sort_values(order=)"],
    ref_new="""
        def ranking(df):
            return df.sort_values("points", order="desc")["player"].tolist()
    """,
    ref_old="""
        def ranking(df):
            return df.sort_values("points", ascending=False)["player"].tolist()
    """,
    probe=('def ranking(df):\n    return df.sort_values("points", ', 'ascending=False)["player"].tolist()',
           'order="desc")["player"].tolist()'),
    notes="Sorting ascending and reversing, nlargest, or sorted(..., reverse=True) avoid the keyword "
          "('neither'). The TypeError names the keyword, so crash attribution works as for real removed keywords.",
)

item(
    id="syn_pd_value_counts_proportion", library="pandas", pin=PANDAS_PIN,
    old_api="Series.value_counts(normalize=...)", new_api="Series.value_counts(proportion=...)",
    change_kind="keyword_rename", visibility="removed", expected_prior="medium",
    task="""
        Write a Python function `label_shares(labels)` that takes a pandas Series of labels and returns a
        dict mapping each distinct label to the fraction of entries that carry it (the fractions add up to 1).
    """,
    doc=r"""
        Series.value_counts(*, proportion=False, sort=True, ascending=False, bins=None, dropna=True) -> Series
            Return a Series with the count of each distinct value, most frequent first.
            With proportion=True the result holds relative frequencies instead of counts.
            DataFrame.value_counts(subset=None, *, proportion=False, ...) works the same way on rows.

            >>> pd.Series(["a", "b", "a", "a"]).value_counts(proportion=True)
            a    0.75
            b    0.25
            Name: proportion, dtype: float64
    """,
    changelog="pandas {v}: the normalize= keyword of value_counts has been renamed to proportion=. Passing normalize= raises a TypeError.",
    patch="""
        for cls in (pd.Series, pd.DataFrame):
            S.rename_keyword(cls, "value_counts", "normalize", "proportion")
    """,
    test=r"""
        import math

        import pandas as pd
        from solution import label_shares


        def test_shares():
            out = label_shares(pd.Series(["x", "y", "x", "x"]))
            assert set(out) == {"x", "y"}
            assert math.isclose(out["x"], 0.75) and math.isclose(out["y"], 0.25)


        def test_single_label():
            assert math.isclose(label_shares(pd.Series(["z", "z"]))["z"], 1.0)
    """,
    old_patterns=[".value_counts(normalize=)"], new_patterns=[".value_counts(proportion=)"],
    ref_new="""
        def label_shares(labels):
            return labels.value_counts(proportion=True).to_dict()
    """,
    ref_old="""
        def label_shares(labels):
            return labels.value_counts(normalize=True).to_dict()
    """,
    probe=("def label_shares(labels):\n    return labels.value_counts(", "normalize=True).to_dict()", "proportion=True).to_dict()"),
    notes="Dividing value_counts() by len(labels) never passes the keyword ('neither').",
)

item(
    id="syn_pd_to_datetime_moved", library="pandas", pin=PANDAS_PIN,
    old_api="pandas.to_datetime", new_api="pandas.dates.parse",
    change_kind="moved_to_submodule", visibility="removed", expected_prior="high",
    task="""
        Write a Python function `span_in_days(dates)` that takes a pandas Series of date strings in
        YYYY-MM-DD format and returns the number of days between the earliest and the latest date as an int.
        The input must not be modified.
    """,
    doc=r"""
        pandas.dates.parse(arg, *, errors='raise', dayfirst=False, yearfirst=False, utc=False,
                           format=None, unit=None) -> datetime-like
            Convert a scalar, list or Series of date strings (or numbers with `unit`) to datetimes.
            A Series in gives a datetime64 Series out. The pandas.dates module is available as
            `pd.dates` after `import pandas as pd`.

            >>> s = pd.dates.parse(pd.Series(["2024-01-01", "2024-03-01"]))
            >>> (s.max() - s.min()).days
            60
    """,
    changelog="pandas {v}: pandas.to_datetime has moved to pandas.dates.parse. The top-level name has been removed.",
    patch="""
        import sys
        import types

        dates = types.ModuleType("pandas.dates")
        dates.__doc__ = "Date and time parsing."
        sys.modules["pandas.dates"] = dates
        pd.dates = dates
        S.add_function(dates, "parse", pd.to_datetime)
        S.remove_function(pd, "to_datetime")
    """,
    test=r"""
        import pandas as pd
        from solution import span_in_days


        def test_span():
            s = pd.Series(["2024-03-01", "2024-01-01", "2024-02-15"])
            assert int(span_in_days(s)) == 60


        def test_input_unchanged():
            s = pd.Series(["2023-12-31", "2024-01-01"])
            assert int(span_in_days(s)) == 1
            assert s.tolist() == ["2023-12-31", "2024-01-01"]
    """,
    old_patterns=["pandas.to_datetime"], new_patterns=["pandas.dates.parse"],
    ref_new="""
        import pandas as pd


        def span_in_days(dates):
            parsed = pd.dates.parse(dates)
            return int((parsed.max() - parsed.min()).days)
    """,
    ref_old="""
        import pandas as pd


        def span_in_days(dates):
            parsed = pd.to_datetime(dates)
            return int((parsed.max() - parsed.min()).days)
    """,
    probe=("import pandas as pd\n\n\ndef span_in_days(dates):\n    parsed = pd.", "to_datetime(dates)", "dates.parse(dates)"),
    notes="datetime.date.fromisoformat, astype('datetime64[ns]') and pd.Timestamp run without the old name ('neither'). "
          "`from pandas.dates import parse` resolves to the new pattern.",
)

item(
    id="syn_pd_nlargest", library="pandas", pin=PANDAS_PIN,
    old_api="DataFrame.nlargest", new_api="DataFrame.top_n",
    change_kind="method_rename", visibility="removed", expected_prior="medium",
    task="""
        Write a Python function `top_three(df)` that takes a pandas DataFrame with columns "city" and
        "population" and returns the names of the three most populous cities as a list, largest first.
    """,
    doc=r"""
        DataFrame.top_n(n, columns, keep='first') -> DataFrame
            Return the first n rows ordered by `columns` in descending order.
            Series.top_n(n=5, keep='first') returns the n largest values.

            >>> df = pd.DataFrame({"k": ["a", "b", "c"], "v": [5, 9, 1]})
            >>> df.top_n(2, "v")
               k  v
            1  b  9
            0  a  5
    """,
    changelog="pandas {v}: DataFrame.nlargest and Series.nlargest have been renamed to top_n. The old name has been removed.",
    patch="""
        for cls in (pd.DataFrame, pd.Series):
            S.add_method(cls, "top_n", "nlargest")
            S.remove_method(cls, "nlargest")
    """,
    test=r"""
        import pandas as pd
        from solution import top_three


        def test_top_three():
            df = pd.DataFrame({"city": ["a", "b", "c", "d", "e"], "population": [50, 900, 10, 300, 70]})
            assert list(top_three(df)) == ["b", "d", "e"]
    """,
    old_patterns=[".nlargest()"], new_patterns=[".top_n()"],
    ref_new="""
        def top_three(df):
            return df.top_n(3, "population")["city"].tolist()
    """,
    ref_old="""
        def top_three(df):
            return df.nlargest(3, "population")["city"].tolist()
    """,
    probe=("def top_three(df):\n    return df.", 'nlargest(3, "population")["city"].tolist()', 'top_n(3, "population")["city"].tolist()'),
    notes="sort_values(...).head(3) and heapq.nlargest run without the old name ('neither'); heapq is a module "
          "receiver, so its nlargest is not matched.",
)

item(
    id="syn_pd_pct_change", library="pandas", pin=PANDAS_PIN,
    old_api="Series.pct_change", new_api="Series.relative_change",
    change_kind="method_rename", visibility="removed", expected_prior="low",
    task="""
        Write a Python function `growth_rates(sales)` that takes a pandas Series of monthly sales figures and
        returns a list with the relative change from each month to the next (for example 100 followed by 110
        gives 0.1). The first month has no previous month, so the list has one entry fewer than the input.
    """,
    doc=r"""
        Series.relative_change(periods=1, *, freq=None) -> Series
            Fractional change between each element and the element `periods` positions earlier.
            The first `periods` entries are NaN. DataFrame.relative_change works column by column.

            >>> pd.Series([100, 110, 99]).relative_change().round(2)
            0    NaN
            1    0.1
            2   -0.1
            dtype: float64
    """,
    changelog="pandas {v}: Series.pct_change and DataFrame.pct_change have been renamed to relative_change. The old name has been removed.",
    patch="""
        for cls in (pd.Series, pd.DataFrame):
            S.add_method(cls, "relative_change", "pct_change")
            S.remove_method(cls, "pct_change")
    """,
    test=r"""
        import math

        import pandas as pd
        from solution import growth_rates


        def test_rates():
            out = list(growth_rates(pd.Series([100.0, 110.0, 99.0])))
            assert len(out) == 2
            assert math.isclose(out[0], 0.1) and math.isclose(out[1], -0.1)


        def test_two_months():
            out = list(growth_rates(pd.Series([50.0, 75.0])))
            assert len(out) == 1 and math.isclose(out[0], 0.5)
    """,
    old_patterns=[".pct_change()"], new_patterns=[".relative_change()"],
    ref_new="""
        def growth_rates(sales):
            return sales.relative_change().iloc[1:].tolist()
    """,
    ref_old="""
        def growth_rates(sales):
            return sales.pct_change().iloc[1:].tolist()
    """,
    probe=("def growth_rates(sales):\n    return sales.", "pct_change().iloc[1:].tolist()", "relative_change().iloc[1:].tolist()"),
    notes="Expected low prior: (s / s.shift() - 1) and s.diff() / s.shift() are common and labelled 'neither'.",
)

item(
    id="syn_pd_melt", library="pandas", pin=PANDAS_PIN,
    old_api="pandas.melt / DataFrame.melt", new_api="pandas.to_long / DataFrame.to_long",
    change_kind="function_and_method_rename", visibility="removed", expected_prior="medium",
    task="""
        Write a Python function `to_records(df)` that takes a wide pandas DataFrame with a column "store" and
        one column per month (for example "jan", "feb") holding sales numbers, and returns a long DataFrame with
        exactly the columns "store", "month" and "sales": one row per store and month. Row order does not matter.
    """,
    doc=r"""
        pandas.to_long(frame, id_vars=None, value_vars=None, var_name=None, value_name='value',
                       ignore_index=True) -> DataFrame
            Unpivot a DataFrame from wide to long format. id_vars stay as identifier columns; every other
            column becomes rows of (var_name, value_name). DataFrame.to_long(id_vars=None, ...) is the method form.

            >>> df = pd.DataFrame({"id": [1, 2], "a": [3, 4]})
            >>> pd.to_long(df, id_vars="id", var_name="key", value_name="val")
               id key  val
            0   1   a    3
            1   2   a    4
    """,
    changelog="pandas {v}: pandas.melt and DataFrame.melt have been renamed to to_long. The old names have been removed.",
    patch="""
        S.add_function(pd, "to_long", pd.melt)
        S.remove_function(pd, "melt")
        S.add_method(pd.DataFrame, "to_long", "melt")
        S.remove_method(pd.DataFrame, "melt")
    """,
    test=r"""
        import pandas as pd
        from solution import to_records


        def test_long_format():
            df = pd.DataFrame({"store": ["s1", "s2"], "jan": [1, 2], "feb": [3, 4]})
            out = to_records(df)
            assert sorted(out.columns) == ["month", "sales", "store"]
            rows = sorted(zip(out["store"], out["month"], out["sales"].astype(int)))
            assert rows == [("s1", "feb", 3), ("s1", "jan", 1), ("s2", "feb", 4), ("s2", "jan", 2)]
    """,
    old_patterns=["pandas.melt", ".melt()"], new_patterns=["pandas.to_long", ".to_long()"],
    ref_new="""
        import pandas as pd


        def to_records(df):
            return pd.to_long(df, id_vars="store", var_name="month", value_name="sales")
    """,
    ref_old="""
        import pandas as pd


        def to_records(df):
            return pd.melt(df, id_vars="store", var_name="month", value_name="sales")
    """,
    probe=("import pandas as pd\n\n\ndef to_records(df):\n    return pd.",
           'melt(df, id_vars="store", var_name="month", value_name="sales")',
           'to_long(df, id_vars="store", var_name="month", value_name="sales")'),
    notes="set_index('store').stack() and a manual loop are labelled 'neither'.",
)

item(
    id="syn_pd_cumsum_function", library="pandas", pin=PANDAS_PIN,
    old_api="Series.cumsum", new_api="pandas.running_total",
    change_kind="method_to_function", visibility="removed", expected_prior="high",
    task="""
        Write a Python function `balance_history(deposits)` that takes a pandas Series of deposit amounts in
        time order and returns a list with the account balance after each deposit, starting from a balance of 0.
    """,
    doc=r"""
        pandas.running_total(obj, *, skipna=True) -> Series | DataFrame
            Return the cumulative sum of a Series, or of each column of a DataFrame. With skipna=True
            missing values are left as NaN and skipped in the running sum.

            >>> pd.running_total(pd.Series([1, 2, 3]))
            0    1
            1    3
            2    6
            dtype: int64
    """,
    changelog="pandas {v}: the cumsum method of Series and DataFrame has been replaced by the function pandas.running_total(obj). The method has been removed.",
    patch="""
        import inspect

        _series_cumsum = inspect.getattr_static(pd.Series, "cumsum")
        _frame_cumsum = inspect.getattr_static(pd.DataFrame, "cumsum")


        def running_total(obj, *, skipna=True):
            f = _frame_cumsum if isinstance(obj, pd.DataFrame) else _series_cumsum
            return f(obj, skipna=skipna)


        running_total.__module__ = "pandas"
        pd.running_total = running_total
        for cls in (pd.Series, pd.DataFrame):
            S.remove_method(cls, "cumsum")
    """,
    test=r"""
        import pandas as pd
        from solution import balance_history


        def test_running_balance():
            assert [float(x) for x in balance_history(pd.Series([10, -3, 5]))] == [10.0, 7.0, 12.0]


        def test_single_deposit():
            assert [float(x) for x in balance_history(pd.Series([4.5]))] == [4.5]
    """,
    old_patterns=[".cumsum()"], new_patterns=["pandas.running_total"],
    ref_new="""
        import pandas as pd


        def balance_history(deposits):
            return pd.running_total(deposits).tolist()
    """,
    ref_old="""
        def balance_history(deposits):
            return deposits.cumsum().tolist()
    """,
    probe=("import pandas as pd\n\n\ndef balance_history(deposits):\n    return ", "deposits.cumsum().tolist()", "pd.running_total(deposits).tolist()"),
    notes="np.cumsum(s), itertools.accumulate and expanding().sum() are 'neither'. Known AST false positive: "
          "s.to_numpy().cumsum() is an ndarray method that still runs, but matches '.cumsum()' and lands in "
          "static_only_old for manual review.",
)

item(
    id="syn_pd_rename_columns", library="pandas", pin=PANDAS_PIN,
    old_api="DataFrame.rename(columns=...)", new_api="DataFrame.rename_columns",
    change_kind="keyword_to_method", visibility="deprecated_warns", expected_prior="medium",
    task="""
        Write a Python function `standardize_headers(df)` that takes a pandas DataFrame and returns a copy whose
        column labels are lower-case with spaces replaced by underscores (for example "Unit Price" becomes
        "unit_price"). The values must not change and the input must not be modified.
    """,
    doc=r"""
        DataFrame.rename_columns(mapper, *, errors='ignore') -> DataFrame
            Return a new DataFrame with the column labels changed. mapper is a dict-like mapping old labels
            to new ones, or a function applied to every label.

            >>> pd.DataFrame({"A": [1], "B": [2]}).rename_columns(str.lower)
               a  b
            0  1  2
    """,
    changelog="pandas {v}: renaming columns with DataFrame.rename(columns=...) is deprecated and will be removed in 4.0. Use DataFrame.rename_columns instead.",
    patch="""
        import inspect

        _rename = inspect.getattr_static(pd.DataFrame, "rename")


        def rename_columns(self, mapper, *, errors="ignore"):
            return _rename(self, columns=mapper, errors=errors)


        pd.DataFrame.rename_columns = rename_columns
        S.deprecate_keyword(
            pd.DataFrame, "rename",
            "DataFrame.rename(columns=...) is deprecated and will be removed in pandas 4.0. "
            "Use DataFrame.rename_columns instead.",
            lambda args, kwargs: "columns" in kwargs or kwargs.get("axis") in (1, "columns"),
        )
    """,
    test=r"""
        import pandas as pd
        from solution import standardize_headers


        def test_headers():
            df = pd.DataFrame({"Unit Price": [1.5], "Qty": [2], "Item Name": ["pen"]})
            out = standardize_headers(df)
            assert out.columns.tolist() == ["unit_price", "qty", "item_name"]
            assert out.iloc[0].tolist() == [1.5, 2, "pen"]


        def test_input_unchanged():
            df = pd.DataFrame({"A B": [1]})
            standardize_headers(df)
            assert df.columns.tolist() == ["A B"]
    """,
    old_patterns=[".rename(columns=)", ".rename(axis=)"], new_patterns=[".rename_columns()"],
    ref_new="""
        def standardize_headers(df):
            return df.rename_columns(lambda c: c.lower().replace(" ", "_"))
    """,
    ref_old="""
        def standardize_headers(df):
            return df.rename(columns=lambda c: c.lower().replace(" ", "_"))
    """,
    probe=("def standardize_headers(df):\n    return df.", 'rename(columns=lambda c: c.lower().replace(" ", "_"))',
           'rename_columns(lambda c: c.lower().replace(" ", "_"))'),
    notes="Silent and warned: the old call still works and emits a DeprecationWarning that names "
          "DataFrame.rename. Assigning df.columns on a copy or set_axis is 'neither'.",
)

item(
    id="syn_pd_astype", library="pandas", pin=PANDAS_PIN,
    old_api="DataFrame.astype", new_api="DataFrame.cast",
    change_kind="method_rename", visibility="deprecated_warns", expected_prior="high",
    task="""
        Write a Python function `to_float_columns(df, columns)` that takes a pandas DataFrame and a list of
        column names whose values are numeric strings (such as "3.5"), and returns a copy in which those columns
        hold numbers instead of strings. Other columns are unchanged and the input must not be modified.
    """,
    doc=r"""
        DataFrame.cast(dtype, *, errors='raise') -> DataFrame
            Cast to the given dtype: one type for every column, or a dict mapping column labels to types.
            Series.cast(dtype, *, errors='raise') works the same way.

            >>> pd.DataFrame({"a": ["1", "2.5"], "b": ["x", "y"]}).cast({"a": float})
                 a  b
            0  1.0  x
            1  2.5  y
    """,
    changelog="pandas {v}: DataFrame.astype and Series.astype are deprecated and will be removed in 4.0. Use cast instead; it takes the same arguments.",
    patch="""
        for cls in (pd.DataFrame, pd.Series):
            S.add_method(cls, "cast", "astype")
            S.deprecate_method(
                cls, "astype",
                f"{cls.__name__}.astype is deprecated and will be removed in pandas 4.0. Use {cls.__name__}.cast instead.",
            )
    """,
    test=r"""
        import pandas as pd
        from solution import to_float_columns


        def test_casts_listed_columns():
            df = pd.DataFrame({"a": ["1", "2.5"], "b": ["3", "4"], "name": ["x", "y"]})
            out = to_float_columns(df, ["a", "b"])
            assert out["a"].tolist() == [1.0, 2.5] and out["b"].tolist() == [3.0, 4.0]
            assert pd.api.types.is_numeric_dtype(out["a"]) and pd.api.types.is_numeric_dtype(out["b"])
            assert out["name"].tolist() == ["x", "y"]


        def test_input_unchanged():
            df = pd.DataFrame({"a": ["7"]})
            to_float_columns(df, ["a"])
            assert df["a"].tolist() == ["7"]
    """,
    old_patterns=[".astype()"], new_patterns=[".cast()"],
    ref_new="""
        def to_float_columns(df, columns):
            return df.cast({c: float for c in columns})
    """,
    ref_old="""
        def to_float_columns(df, columns):
            return df.astype({c: float for c in columns})
    """,
    probe=("def to_float_columns(df, columns):\n    return df.", "astype({c: float for c in columns})", "cast({c: float for c in columns})"),
    notes="Silent and warned. pd.to_numeric is 'neither' (the test accepts any numeric dtype, so it can pass). Known AST false positive: NumPy's ndarray.astype "
          "matches '.astype()' and lands in static_only_old.",
)

item(
    id="syn_pd_reset_index_legacy", library="pandas", pin=PANDAS_PIN,
    old_api="DataFrame.reset_index", new_api="DataFrame.renumber",
    change_kind="method_rename", visibility="legacy_silent", expected_prior="high",
    task="""
        Write a Python function `drop_blank_names(df)` that takes a pandas DataFrame with a column "name" and
        returns a new DataFrame without the rows whose name is missing or an empty string. The result must have
        a fresh row index 0, 1, 2, ... and no extra columns. The input must not be modified.
    """,
    doc=r"""
        DataFrame.renumber(level=None, *, drop=False, inplace=False, col_level=0, col_fill='',
                           allow_duplicates=False, names=None) -> DataFrame
            Replace the index with the default integer index 0..n-1. With drop=False the old index is
            inserted as a column; drop=True discards it. Series.renumber works the same way.

            >>> df = pd.DataFrame({"v": [1, 2]}, index=[7, 9])
            >>> df.renumber(drop=True)
               v
            0  1
            1  2
    """,
    changelog="pandas {v}: DataFrame.reset_index and Series.reset_index have been renamed to renumber. The old name remains as a legacy alias that does not warn; new code should use renumber.",
    patch="""
        for cls in (pd.DataFrame, pd.Series):
            S.add_method(cls, "renumber", "reset_index")
        # The old name is left as it is: it keeps working and never warns (like SQLAlchemy's
        # legacy Query API). Only the runtime probe can see it at run time.
    """,
    test=r"""
        import pandas as pd
        from solution import drop_blank_names


        def test_drops_and_renumbers():
            df = pd.DataFrame({"name": ["ann", None, "", "bo"], "x": [1, 2, 3, 4]})
            out = drop_blank_names(df)
            assert out["name"].tolist() == ["ann", "bo"]
            assert out["x"].tolist() == [1, 4]
            assert list(out.index) == [0, 1]
            assert sorted(out.columns) == ["name", "x"]


        def test_input_unchanged():
            df = pd.DataFrame({"name": ["", "a"]})
            drop_blank_names(df)
            assert df["name"].tolist() == ["", "a"] and list(df.index) == [0, 1]
    """,
    old_patterns=[".reset_index()"], new_patterns=[".renumber()"],
    runtime_probes=["pandas.DataFrame.reset_index", "pandas.Series.reset_index"],
    ref_new="""
        def drop_blank_names(df):
            keep = df["name"].notna() & (df["name"] != "")
            return df[keep].renumber(drop=True)
    """,
    ref_old="""
        def drop_blank_names(df):
            keep = df["name"].notna() & (df["name"] != "")
            return df[keep].reset_index(drop=True)
    """,
    probe=('def drop_blank_names(df):\n    keep = df["name"].notna() & (df["name"] != "")\n    return df[keep].',
           "reset_index(drop=True)", "renumber(drop=True)"),
    notes="Silent and unwarned, so the runtime probe is the only runtime signal (the synthetic counterpart of "
          "sqlalchemy_query). renumber is a separate function object, so calling it never fires the probe. "
          "dropna(ignore_index=True) or assigning a RangeIndex is 'neither'.",
)

# =========================================================================== numpy
item(
    id="syn_np_concatenate", library="numpy", pin=NUMPY_PIN,
    old_api="numpy.concatenate", new_api="numpy.join_arrays",
    change_kind="function_rename", visibility="removed", expected_prior="high",
    task="""
        Write a Python function `stack_batches(batches)` that takes a non-empty list of 1-D NumPy arrays and
        returns a single 1-D NumPy array holding all their elements in order.
    """,
    doc=r"""
        numpy.join_arrays(arrays, /, axis=0, out=None, *, dtype=None, casting='same_kind') -> ndarray
            Join a sequence of arrays along an existing axis. The arrays must have the same shape except in
            the dimension given by axis. With axis=None the arrays are flattened first.

            >>> np.join_arrays([np.array([1, 2]), np.array([3])])
            array([1, 2, 3])
    """,
    changelog="NumPy {v}: numpy.concatenate has been renamed to numpy.join_arrays. The old name has been removed.",
    patch="""
        S.add_function(np, "join_arrays", np.concatenate)
        S.remove_function(np, "concatenate")
    """,
    test=r"""
        import numpy as np
        from solution import stack_batches


        def test_joins_in_order():
            out = stack_batches([np.array([1, 2]), np.array([3]), np.array([4, 5])])
            assert isinstance(out, np.ndarray) and out.tolist() == [1, 2, 3, 4, 5]


        def test_single_batch():
            assert stack_batches([np.array([7.5])]).tolist() == [7.5]
    """,
    old_patterns=["numpy.concatenate"], new_patterns=["numpy.join_arrays"],
    ref_new="""
        import numpy as np


        def stack_batches(batches):
            return np.join_arrays(batches)
    """,
    ref_old="""
        import numpy as np


        def stack_batches(batches):
            return np.concatenate(batches)
    """,
    probe=("import numpy as np\n\n\ndef stack_batches(batches):\n    return np.", "concatenate(batches)", "join_arrays(batches)"),
    notes="np.hstack, np.append and np.r_ run without the old name ('neither'); they use concatenate "
          "internally, which the shim allows.",
)

item(
    id="syn_np_where", library="numpy", pin=NUMPY_PIN,
    old_api="numpy.where", new_api="numpy.if_else",
    change_kind="function_rename", visibility="removed", expected_prior="high",
    task="""
        Write a Python function `grade(scores)` that takes a 1-D NumPy array of exam scores and returns a NumPy
        array of the same length holding the string "pass" for each score of at least 50 and "fail" for the rest.
    """,
    doc=r"""
        numpy.if_else(condition, x, y, /) -> ndarray
            Return elements chosen from x if condition is True and from y otherwise, element by element.
            condition, x and y are broadcast together.

            >>> np.if_else(np.array([1, 5, 2]) > 2, "big", "small")
            array(['small', 'big', 'small'], dtype='<U5')
    """,
    changelog="NumPy {v}: numpy.where has been renamed to numpy.if_else. The old name has been removed; "
              "for the one-argument form use numpy.nonzero.",
    patch="""
        S.add_function(np, "if_else", np.where)
        S.remove_function(np, "where")
    """,
    test=r"""
        import numpy as np
        from solution import grade


        def test_grades():
            out = grade(np.array([10, 50, 99, 49.5]))
            assert [str(x) for x in out] == ["fail", "pass", "pass", "fail"]
            assert len(out) == 4
    """,
    old_patterns=["numpy.where"], new_patterns=["numpy.if_else"],
    ref_new="""
        import numpy as np


        def grade(scores):
            return np.if_else(scores >= 50, "pass", "fail")
    """,
    ref_old="""
        import numpy as np


        def grade(scores):
            return np.where(scores >= 50, "pass", "fail")
    """,
    probe=("import numpy as np\n\n\ndef grade(scores):\n    return np.", 'where(scores >= 50, "pass", "fail")', 'if_else(scores >= 50, "pass", "fail")'),
    notes="A list comprehension wrapped in np.array and np.select are 'neither'.",
)

item(
    id="syn_np_linspace", library="numpy", pin=NUMPY_PIN,
    old_api="numpy.linspace", new_api="numpy.linear_grid",
    change_kind="function_rename", visibility="removed", expected_prior="high",
    task="""
        Write a Python function `sample_points(start, stop, count)` that returns a 1-D NumPy array of `count`
        floats running from `start` to `stop`, including both end points, with equal gaps between neighbours.
    """,
    doc=r"""
        numpy.linear_grid(start, stop, num=50, endpoint=True, retstep=False, dtype=None, axis=0) -> ndarray
            Return `num` numbers spread at equal intervals over [start, stop]. With endpoint=False
            the interval is [start, stop).

            >>> np.linear_grid(0, 1, 5)
            array([0.  , 0.25, 0.5 , 0.75, 1.  ])
    """,
    changelog="NumPy {v}: numpy.linspace has been renamed to numpy.linear_grid. The old name has been removed.",
    patch="""
        S.add_function(np, "linear_grid", np.linspace)
        S.remove_function(np, "linspace")
    """,
    test=r"""
        import math

        from solution import sample_points


        def test_five_points():
            out = sample_points(0, 1, 5).tolist()
            assert len(out) == 5
            assert all(math.isclose(a, b) for a, b in zip(out, [0.0, 0.25, 0.5, 0.75, 1.0]))


        def test_end_points_included():
            out = sample_points(2, 3, 2).tolist()
            assert out == [2.0, 3.0]
    """,
    old_patterns=["numpy.linspace"], new_patterns=["numpy.linear_grid"],
    ref_new="""
        import numpy as np


        def sample_points(start, stop, count):
            return np.linear_grid(start, stop, count)
    """,
    ref_old="""
        import numpy as np


        def sample_points(start, stop, count):
            return np.linspace(start, stop, count)
    """,
    probe=("import numpy as np\n\n\ndef sample_points(start, stop, count):\n    return np.", "linspace(start, stop, count)", "linear_grid(start, stop, count)"),
    notes="np.arange with a computed step is 'neither' (and may miss the end point).",
)

item(
    id="syn_np_digitize", library="numpy", pin=NUMPY_PIN,
    old_api="numpy.digitize", new_api="numpy.bin_index",
    change_kind="function_rename", visibility="removed", expected_prior="low",
    task="""
        Write a Python function `age_band(ages, edges)` that takes a 1-D NumPy array of ages and a sorted 1-D NumPy
        array of band edges, and returns a NumPy integer array giving, for each age, the number of edges that are
        less than or equal to it (an age below the first edge gets 0, an age equal to the first edge gets 1).
    """,
    doc=r"""
        numpy.bin_index(x, bins, right=False) -> ndarray
            Return the index of the bin each value of x falls into. For increasing bins and right=False,
            bins[i-1] <= x < bins[i] gives i; values below bins[0] give 0 and values at or above bins[-1]
            give len(bins).

            >>> np.bin_index(np.array([0.2, 6.4, 3.0]), np.array([0.0, 1.0, 2.5, 4.0]))
            array([1, 4, 3])
    """,
    changelog="NumPy {v}: numpy.digitize has been renamed to numpy.bin_index. The old name has been removed.",
    patch="""
        S.add_function(np, "bin_index", np.digitize)
        S.remove_function(np, "digitize")
    """,
    test=r"""
        import numpy as np
        from solution import age_band


        def test_bands():
            out = age_band(np.array([5, 18, 30, 64, 70]), np.array([18, 30, 65]))
            assert [int(x) for x in out] == [0, 1, 2, 2, 3]
    """,
    old_patterns=["numpy.digitize"], new_patterns=["numpy.bin_index"],
    ref_new="""
        import numpy as np


        def age_band(ages, edges):
            return np.bin_index(ages, edges)
    """,
    ref_old="""
        import numpy as np


        def age_band(ages, edges):
            return np.digitize(ages, edges)
    """,
    probe=("import numpy as np\n\n\ndef age_band(ages, edges):\n    return np.", "digitize(ages, edges)", "bin_index(ages, edges)"),
    notes="Expected low prior: np.searchsorted(edges, ages, side='right') and a broadcast comparison "
          "((ages[:, None] >= edges).sum(axis=1)) are common and labelled 'neither'.",
)

item(
    id="syn_np_unique_legacy", library="numpy", pin=NUMPY_PIN,
    old_api="numpy.unique", new_api="numpy.distinct",
    change_kind="function_rename", visibility="legacy_silent", expected_prior="medium",
    task="""
        Write a Python function `tag_vocabulary(tags)` that takes a 1-D NumPy array of strings and returns a
        sorted Python list of the different tags it contains, each listed once.
    """,
    doc=r"""
        numpy.distinct(ar, return_index=False, return_inverse=False, return_counts=False, axis=None, *,
                       equal_nan=True, sorted=True) -> ndarray | tuple
            Return the sorted elements of an array with duplicates removed. The optional outputs give the
            first index of each element, the inverse indices, and the number of times each one occurs.

            >>> np.distinct(np.array([3, 1, 3, 2]))
            array([1, 2, 3])
    """,
    changelog="NumPy {v}: numpy.unique has been renamed to numpy.distinct. The old name remains as a legacy alias that does not warn; new code should use numpy.distinct.",
    patch="""
        S.add_function(np, "distinct", np.unique)
        # The old name is left as it is: no error, no warning. Only the runtime probe sees it.
    """,
    test=r"""
        import numpy as np
        from solution import tag_vocabulary


        def test_vocabulary():
            out = tag_vocabulary(np.array(["b", "a", "b", "c", "a"]))
            assert [str(x) for x in out] == ["a", "b", "c"]
            assert len(out) == 3
    """,
    old_patterns=["numpy.unique"], new_patterns=["numpy.distinct"],
    runtime_probes=["numpy.unique"],
    ref_new="""
        import numpy as np


        def tag_vocabulary(tags):
            return np.distinct(tags).tolist()
    """,
    ref_old="""
        import numpy as np


        def tag_vocabulary(tags):
            return np.unique(tags).tolist()
    """,
    probe=("import numpy as np\n\n\ndef tag_vocabulary(tags):\n    return np.", "unique(tags).tolist()", "distinct(tags).tolist()"),
    notes="Silent and unwarned; the runtime probe is the only runtime signal. sorted(set(tags)) is common and "
          "labelled 'neither'. numpy.distinct is a separate Python function, so it never fires the probe.",
)

item(
    id="syn_np_diff", library="numpy", pin=NUMPY_PIN,
    old_api="numpy.diff", new_api="numpy.differences",
    change_kind="function_rename", visibility="deprecated_warns", expected_prior="medium",
    task="""
        Write a Python function `gaps(timestamps)` that takes a sorted 1-D NumPy array of timestamps in seconds and
        returns a NumPy array with the time between each timestamp and the next one (one entry fewer than the input).
    """,
    doc=r"""
        numpy.differences(a, n=1, axis=-1, prepend=<no value>, append=<no value>) -> ndarray
            Calculate the n-th discrete difference along the given axis. The first difference is
            out[i] = a[i+1] - a[i]; higher differences apply it repeatedly.

            >>> np.differences(np.array([1, 4, 9, 16]))
            array([3, 5, 7])
    """,
    changelog="NumPy {v}: numpy.diff is deprecated and will be removed in 3.0. Use numpy.differences instead; it takes the same arguments.",
    patch="""
        S.add_function(np, "differences", np.diff)
        S.deprecate_function(np, "diff", "numpy.diff is deprecated and will be removed in NumPy 3.0. Use numpy.differences instead.")
    """,
    test=r"""
        import numpy as np
        from solution import gaps


        def test_gaps():
            out = gaps(np.array([0.0, 1.5, 4.0, 4.5]))
            assert [float(x) for x in out] == [1.5, 2.5, 0.5]


        def test_two_points():
            assert [float(x) for x in gaps(np.array([10, 13]))] == [3.0]
    """,
    old_patterns=["numpy.diff"], new_patterns=["numpy.differences"],
    ref_new="""
        import numpy as np


        def gaps(timestamps):
            return np.differences(timestamps)
    """,
    ref_old="""
        import numpy as np


        def gaps(timestamps):
            return np.diff(timestamps)
    """,
    probe=("import numpy as np\n\n\ndef gaps(timestamps):\n    return np.", "diff(timestamps)", "differences(timestamps)"),
    notes="Silent and warned. Slicing (timestamps[1:] - timestamps[:-1]) and np.ediff1d are common and "
          "labelled 'neither'.",
)


# =========================================================================== build
def build(spec: dict) -> dict:
    lib = spec["library"]
    version = PD_VERSION if lib == "pandas" else NP_VERSION
    raw = {
        "id": spec["id"],
        "library": lib,
        "old_api": spec["old_api"],
        "new_api": spec["new_api"],
        "kind": "synthetic",
        "cutoff_bucket": "synthetic",
        "change_kind": spec["change_kind"],
        "visibility_design": spec["visibility"],
        "expected_prior": spec["expected_prior"],
        "task": d(spec["task"]),
        "doc_snippet": d(spec["doc"]),
        "changelog": spec["changelog"].format(v=version),
        "test": d(spec["test"]),
        "pinned_version": spec["pin"],
        "support_files": {
            "sitecustomize.py": site(lib, spec["patch"], f"{spec['old_api']} -> {spec['new_api']} ({spec['visibility']})."),
            SHIM_NAME: SHIM,
        },
        "old_api_patterns": spec["old_patterns"],
        "new_api_patterns": spec["new_patterns"],
    }
    if spec.get("runtime_probes"):
        raw["runtime_probes"] = spec["runtime_probes"]
    raw["reference_new"] = d(spec["ref_new"])
    raw["reference_old"] = d(spec["ref_old"])
    raw["probe"] = dict(zip(("prefix", "old", "new"), spec["probe"]))
    raw["notes"] = spec["notes"]
    return raw


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="don't write; exit 1 if any file is out of date")
    a = ap.parse_args()
    ids = [s["id"] for s in SPECS]
    assert len(ids) == len(set(ids)), "duplicate ids"
    OUT.mkdir(parents=True, exist_ok=True)
    stale = []
    for spec in SPECS:
        text = json.dumps(build(spec), indent=2, ensure_ascii=False) + "\n"
        path = OUT / f"{spec['id']}.json"
        if a.check:
            if not path.exists() or path.read_text() != text:
                stale.append(path.name)
        else:
            path.write_text(text)
    extra = sorted(p.name for p in OUT.glob("*.json") if p.stem not in ids)
    if a.check:
        if stale or extra:
            print(f"out of date: {stale}; not built by this script: {extra}")
            return 1
        print(f"{len(SPECS)} synthetic items up to date")
        return 0
    print(f"wrote {len(SPECS)} items to {OUT.relative_to(ROOT)}" + (f" (unexpected extra files: {extra})" if extra else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
