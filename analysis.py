"""Correct, reproducible cleaning and customer-concentration calculations.

Definitions:
- Administrative/non-product rows are identified by explicit stock codes or
  exact administrative descriptions only (never by substring matching, which
  would wrongly exclude products such as COFFEE, TOFFEE, or FEEDER items).
  They are reported separately and excluded from product revenue.
- Cancellations/returns (invoice starting with C or Quantity < 0) are kept in
  net revenue. Negative-quantity rows without a C invoice are treated the
  same way: they reduce net revenue rather than being deleted.
- Exact duplicate rows are kept: identical lines can be legitimate repeated
  purchases, and there is no line-level key proving they are recording
  errors. Their count is reported in the audit.
- Rows with UnitPrice <= 0 are excluded from revenue and reported; prices
  are never invented.
- Missing CustomerID stays missing. Customer concentration uses identified
  customers only, and coverage is reported so the denominator is explicit.
"""

import math

import pandas as pd

ADMIN_CODES = {
    "POST",
    "DOT",
    "M",
    "D",
    "S",
    "C2",
    "B",
    "BANK CHARGES",
    "AMAZONFEE",
    "CRUK",
}
# Exact descriptions only (case-insensitive, stripped). Substring matching
# is deliberately avoided: "FEE" appears in COFFEE/TOFFEE/FEEDER products.
ADMIN_DESCRIPTIONS = {
    "postage",
    "dotcom postage",
    "manual",
    "discount",
    "samples",
    "carriage",
    "next day carriage",
    "bank charges",
    "amazon fee",
    "cruk commission",
    "adjust bad debt",
    "adjust",
    "taig adjust",
    "taig adjust no stock",
    "amazon adjust",
    "dotcom adjust",
    "packing charge",
    "samples/damages",
    "show samples",
    "damages/samples",
}


def _format_customer_id(value):
    if pd.isna(value):
        return pd.NA
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value).strip()
    return str(int(number)) if number.is_integer() else str(value).strip()


def clean_transactions(df):
    out = df.copy()
    out["InvoiceNo"] = out["InvoiceNo"].astype(str)
    out["StockCode"] = out["StockCode"].astype(str).str.strip()
    # Preserve missing CustomerID; only format observed IDs.
    out["CustomerID"] = out["CustomerID"].apply(_format_customer_id)
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"], errors="coerce")
    out["Quantity"] = pd.to_numeric(out["Quantity"], errors="coerce")
    out["UnitPrice"] = pd.to_numeric(out["UnitPrice"], errors="coerce")
    out["TotalPrice"] = out["Quantity"] * out["UnitPrice"]
    out["is_cancellation_or_return"] = out["InvoiceNo"].str.startswith("C") | (
        out["Quantity"] < 0
    )
    description = out["Description"].astype("string").str.strip().str.lower()
    out["is_administrative"] = out["StockCode"].str.upper().isin(
        ADMIN_CODES
    ) | description.isin(ADMIN_DESCRIPTIONS)
    out["is_invalid_price"] = out["UnitPrice"].isna() | (out["UnitPrice"] <= 0)
    out["is_product_revenue_row"] = (
        ~out["is_administrative"]
        & ~out["is_invalid_price"]
        & out["Quantity"].notna()
        & (out["Quantity"] != 0)
    )
    audit = {
        "rows_in": len(out),
        "exact_duplicate_rows_kept": int(df.duplicated().sum()),
        "missing_customer_rows": int(out["CustomerID"].isna().sum()),
        "missing_description_rows": int(out["Description"].isna().sum()),
        "cancellation_or_return_rows": int(out["is_cancellation_or_return"].sum()),
        "administrative_rows": int(out["is_administrative"].sum()),
        "invalid_price_rows": int(out["is_invalid_price"].sum()),
        "product_revenue_rows": int(out["is_product_revenue_row"].sum()),
    }
    sales = out[out["is_product_revenue_row"]].copy()
    audit.update(
        {
            "gross_product_revenue_gbp": float(
                sales.loc[sales["Quantity"] > 0, "TotalPrice"].sum()
            ),
            "returns_revenue_gbp": float(
                sales.loc[sales["Quantity"] < 0, "TotalPrice"].sum()
            ),
            "net_product_revenue_gbp": float(sales["TotalPrice"].sum()),
            "missing_customer_net_revenue_gbp": float(
                sales.loc[sales["CustomerID"].isna(), "TotalPrice"].sum()
            ),
            "identified_customer_net_revenue_gbp": float(
                sales.loc[sales["CustomerID"].notna(), "TotalPrice"].sum()
            ),
        }
    )
    return out, sales, audit


def customer_concentration(sales, fractions=(0.01, 0.05, 0.10, 0.20)):
    identified = sales[sales["CustomerID"].notna()]
    by_customer = (
        identified.groupby("CustomerID")["TotalPrice"]
        .sum()
        .sort_values(ascending=False)
    )
    total = float(by_customer.sum())
    result = {
        "identified_customers": len(by_customer),
        "identified_customer_net_revenue_gbp": total,
    }
    for fraction in fractions:
        n = max(1, math.ceil(len(by_customer) * fraction)) if len(by_customer) else 0
        result[f"top_{fraction:.0%}_share_of_identified_customer_revenue"] = (
            float(by_customer.head(n).sum() / total) if total else None
        )
    return result


def build_summary(df):
    """Single source for every figure shown in README and the charts."""
    _, sales, audit = clean_transactions(df)
    monthly = (
        sales.dropna(subset=["InvoiceDate"])
        .groupby(sales["InvoiceDate"].dt.to_period("M"))["TotalPrice"]
        .sum()
    )
    country = sales.groupby("Country")["TotalPrice"].sum().sort_values(ascending=False)
    products = (
        sales.groupby(["StockCode", "Description"], dropna=False)["TotalPrice"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )
    return {
        "currency": "GBP",
        "audit": audit,
        "customer_concentration": customer_concentration(sales),
        "monthly_net_product_revenue_gbp": {
            str(period): float(value) for period, value in monthly.items()
        },
        "country_net_product_revenue_gbp": {
            str(name): float(value) for name, value in country.items()
        },
        "top_products_by_net_revenue_gbp": [
            {
                "stock_code": str(code),
                "description": None if pd.isna(desc) else str(desc),
                "net_revenue_gbp": float(value),
            }
            for (code, desc), value in products.items()
        ],
    }
