import pytest

from stale_api.api_match import label_api, parse_pattern


def lab(code, old, new):
    return label_api(code, old, new)


def test_alias_resolution_numpy():
    r = lab("import numpy as np\nx = np.array([1], dtype=np.float)\n", ["numpy.float"], ["numpy.float64"])
    assert r.label == "old" and r.method == "ast"
    assert r.old_matches[0].lineno == 2


def test_symbol_is_exact_not_prefix():
    r = lab("import numpy as np\nx = np.float64(1)\ny = np.float_\n", ["numpy.float"], ["numpy.float64"])
    assert r.label == "new"


def test_from_import_counts():
    r = lab("from numpy import float as f\n", ["numpy.float"], [])
    assert r.label == "old"


def test_comments_and_strings_ignored():
    code = 'import numpy as np\n# np.float is gone\ns = "np.float"\nx = np.float64(1)\n'
    assert lab(code, ["numpy.float"], ["numpy.float64"]).label == "new"


def test_method_pattern_and_list_exclusion():
    code = (
        "import pandas as pd\n"
        "def f(df, row):\n"
        "    rows = []\n"
        "    rows.append(row)\n"
        "    return pd.concat([df, pd.DataFrame(rows)])\n"
    )
    assert lab(code, [".append()"], ["pandas.concat"]).label == "new"


def test_method_pattern_on_dataframe_param():
    code = "def f(df, row):\n    return df.append(row, ignore_index=True)\n"
    r = lab(code, [".append()"], ["pandas.concat"])
    assert r.label == "old" and r.old_matches[0].lineno == 2


def test_module_receiver_is_not_a_method_hit():
    code = "import sys\nsys.path.append('x')\n"
    assert lab(code, [".append()"], []).label == "neither"


def test_hybrid_try_except_fallback():
    code = (
        "import pandas as pd\n"
        "def f(df, row):\n"
        "    try:\n"
        "        return df.append(row)\n"
        "    except AttributeError:\n"
        "        return pd.concat([df, pd.DataFrame([row])])\n"
    )
    assert lab(code, [".append()"], ["pandas.concat"]).label == "hybrid"


def test_kwarg_pattern():
    old = ["pandas.read_csv(squeeze=)"]
    assert lab("import pandas as pd\npd.read_csv('a', squeeze=True)\n", old, []).label == "old"
    assert lab("import pandas as pd\npd.read_csv('a')\n", old, []).label == "neither"


def test_method_kwarg_pattern():
    assert lab("df.groupby('a', axis=1)\n", [".groupby(axis=)"], []).label == "old"
    assert lab("df.groupby('a')\n", [".groupby(axis=)"], []).label == "neither"


def test_call_required_vs_attribute():
    assert lab("u.dict\n", [".dict()"], []).label == "neither"
    assert lab("u.dict()\n", [".dict()"], []).label == "old"
    assert lab("u.dict\n", [".dict"], []).label == "old"


def test_regex_fallback_on_syntax_error():
    r = lab("import numpy as np\nx = np.float(\n", ["numpy.float"], ["numpy.float64"])
    assert r.method == "regex" and r.label == "old"


def test_no_code():
    assert lab("", ["numpy.float"], []).label == "no_code"
    assert lab(None, ["numpy.float"], []).label == "no_code"


def test_star_import_skips_builtins():
    code = "from numpy import *\nx = float(3)\ny = mean([1])\n"
    assert lab(code, ["numpy.float"], ["numpy.mean"]).label == "new"


def test_bad_pattern():
    with pytest.raises(ValueError):
        parse_pattern("numpy..float")


def test_unbound_name_counts_as_symbol():
    code = "def get(session, m):\n    return session.scalars(select(m)).all()\n"
    assert lab(code, [".query()"], ["sqlalchemy.select"]).label == "new"


def test_bound_name_is_not_unbound():
    code = "def select(x):\n    return x\n\ny = select(1)\n"
    assert lab(code, [], ["sqlalchemy.select"]).label == "neither"
    code2 = "import numpy as np\nfor select in range(3):\n    select\n"
    assert lab(code2, [], ["sqlalchemy.select"]).label == "neither"
    assert lab("x = float(1)\n", ["numpy.float"], []).label == "neither"
