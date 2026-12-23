import pytest

from src.data import clean, load_clean


def test_blank_total_charges_become_zero(raw_df):
    cleaned = clean(raw_df)
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert (cleaned["TotalCharges"].iloc[:3] == 0.0).all()


def test_blank_and_recorded_zero_differ_after_one_month(raw_df):
    # The fixture leaves the first customer's total blank.
    raw_df.loc[0, "tenure"] = 1
    with pytest.raises(ValueError, match="TotalCharges"):
        clean(raw_df)

    raw_df.loc[0, "TotalCharges"] = "0"
    assert clean(raw_df).loc[0, "TotalCharges"] == 0.0


def test_customer_id_is_dropped(raw_df):
    assert "customerID" not in clean(raw_df).columns


def test_target_is_encoded_as_0_and_1(raw_df):
    expected = [1 if label == "Yes" else 0 for label in raw_df["Churn"]]
    assert clean(raw_df)["Churn"].tolist() == expected


def test_input_dataframe_is_not_modified(raw_df):
    before = raw_df.copy()
    clean(raw_df)
    assert raw_df.equals(before)


@pytest.mark.parametrize(
    "bad_label", ["yes", "", None], ids=["lowercase", "empty", "missing"]
)
def test_unknown_churn_label_is_rejected(raw_df, bad_label):
    """A bad label must raise an error, not silently count as 'No churn'."""
    raw_df.loc[0, "Churn"] = bad_label
    with pytest.raises(ValueError, match="Churn"):
        clean(raw_df)


def test_load_clean_reads_csv(raw_df, tmp_path):
    path = tmp_path / "telco.csv"
    raw_df.to_csv(path, index=False)
    assert len(load_clean(str(path))) == len(raw_df)
