import pandas as pd

from analysis import build_summary, clean_transactions, customer_concentration


def frame(rows):
    base = {
        "InvoiceNo": "1",
        "StockCode": "85123A",
        "Description": "Widget",
        "Quantity": 1,
        "InvoiceDate": "2011-11-01",
        "UnitPrice": 10.0,
        "CustomerID": 123.0,
        "Country": "United Kingdom",
    }
    return pd.DataFrame([{**base, **row} for row in rows])


def test_missing_customer_is_not_a_customer_and_returns_are_net():
    df = frame(
        [
            {"InvoiceNo": "1", "Quantity": 2},
            {"InvoiceNo": "2", "CustomerID": None},
            {"InvoiceNo": "C3", "Quantity": -1},
            {
                "InvoiceNo": "4",
                "StockCode": "POST",
                "Description": "POSTAGE",
                "UnitPrice": 5.0,
                "CustomerID": None,
            },
        ]
    )
    _, sales, audit = clean_transactions(df)
    assert audit["missing_customer_rows"] == 2
    assert audit["net_product_revenue_gbp"] == 20.0
    assert customer_concentration(sales)["identified_customers"] == 1


def test_fee_substring_products_are_not_administrative():
    # Regression: substring "FEE" must not exclude COFFEE/TOFFEE/FEEDER.
    df = frame(
        [
            {"Description": "SET OF TEA COFFEE SUGAR TINS PANTRY"},
            {"Description": "BAKING MOULD TOFFEE CUP CHOCOLATE"},
            {"Description": "BIRD FEEDER"},
            {"StockCode": "AMAZONFEE", "Description": "AMAZON FEE"},
            {"StockCode": "C2", "Description": "CARRIAGE"},
            {"Description": "BLACK BAROQUE CARRIAGE CLOCK"},
            {"StockCode": "PADS", "Description": "PADS TO MATCH ALL CUSHIONS"},
        ]
    )
    out, _, audit = clean_transactions(df)
    assert audit["administrative_rows"] == 2
    assert audit["net_product_revenue_gbp"] == 50.0
    assert not out.loc[
        out["Description"].str.contains("COFFEE"), "is_administrative"
    ].any()


def test_invalid_prices_excluded_not_imputed_and_text_customer_id():
    df = frame(
        [
            {"UnitPrice": 0.0},
            {"UnitPrice": -3.0},
            {"CustomerID": "guest-7"},
            {"Quantity": -2, "InvoiceNo": "9"},  # return without C invoice
        ]
    )
    _, sales, audit = clean_transactions(df)
    assert audit["invalid_price_rows"] == 2
    assert audit["net_product_revenue_gbp"] == -10.0
    assert "guest-7" in set(sales["CustomerID"])


def test_duplicates_kept_and_counted_and_summary_is_single_source():
    df = frame([{}, {}, {"Country": "France", "InvoiceDate": "2011-10-01"}])
    summary = build_summary(df)
    assert summary["audit"]["exact_duplicate_rows_kept"] == 1
    assert summary["audit"]["net_product_revenue_gbp"] == 30.0
    assert summary["monthly_net_product_revenue_gbp"] == {
        "2011-10": 10.0,
        "2011-11": 20.0,
    }
    assert summary["country_net_product_revenue_gbp"]["France"] == 10.0
    assert summary["top_products_by_net_revenue_gbp"][0]["net_revenue_gbp"] == 30.0
    concentration = summary["customer_concentration"]
    assert concentration["top_20%_share_of_identified_customer_revenue"] == 1.0
