"""UCI Online Retail (CC BY 4.0) purchase-event adapter.
Chen, D. (2015), https://doi.org/10.24432/C5BW33.
Only positive completed purchases become implicit interactions; returns,
cancellations, missing customer IDs and non-merchandise codes are excluded.
"""
from __future__ import annotations
import hashlib
import re
from pathlib import Path

import pandas as pd
from .data import save_data, EVENT_COLUMNS, ITEM_COLUMNS

SOURCE = "https://archive.ics.uci.edu/dataset/352/online-retail"
DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
REQUIRED = {"InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"}
# Stock codes normally contain a five-digit core, optionally followed by a suffix.
# Exclude non-merchandise entries such as postage and manually adjusted charges.
CODE = re.compile(r"^\d{5}[A-Za-z0-9]*$")


def ingest_retail(path: Path, out: Path, user_fraction=1.0, *, source_note="UCI Online Retail supplied file"):
    if not 0 < user_fraction <= 1:
        raise ValueError("user_fraction must be in (0,1]")
    if path.suffix.lower() == ".xlsx":
        frame = pd.read_excel(path, engine="openpyxl", dtype={"StockCode": str, "InvoiceNo": str})
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, dtype={"StockCode": str, "InvoiceNo": str}, encoding="utf-8-sig")
    else:
        raise ValueError("Online Retail input must be XLSX or CSV")
    if not REQUIRED.issubset(frame.columns):
        raise ValueError(f"Missing retail columns: {sorted(REQUIRED - set(frame.columns))}")
    raw_rows = len(frame)
    frame = frame.dropna(subset=["CustomerID", "StockCode", "Description", "InvoiceDate", "InvoiceNo"]).copy()
    frame["StockCode"] = frame.StockCode.astype(str).str.strip().str.upper()
    frame["Quantity"] = pd.to_numeric(frame.Quantity, errors="coerce")
    frame["UnitPrice"] = pd.to_numeric(frame.UnitPrice, errors="coerce")
    # UCI dates are day-first, or actual datetime cells in the XLSX.
    if not pd.api.types.is_datetime64_any_dtype(frame.InvoiceDate):
        frame["InvoiceDate"] = pd.to_datetime(frame.InvoiceDate, format="mixed", dayfirst=True, errors="coerce")
    frame = frame.dropna(subset=["InvoiceDate", "Quantity", "UnitPrice"])
    frame = frame[(frame.Quantity > 0) & (frame.UnitPrice > 0) &
                  ~frame.InvoiceNo.astype(str).str.upper().str.startswith("C") &
                  frame.StockCode.str.fullmatch(CODE)].copy()
    frame = frame[frame.Description.astype(str).str.strip() != ""].copy()
    # Use stable synthetic profile labels instead of exposing source customer IDs.
    customers = frame.CustomerID.astype(str)
    allowed = {u for u in customers.unique() if int.from_bytes(hashlib.blake2b(u.encode(), digest_size=8).digest(), "big") / 2**64 < user_fraction}
    frame = frame[customers.isin(allowed)].copy()
    if frame.empty:
        raise ValueError("No valid purchase rows after filtering")
    profiles = {u: f"retail-{i:05d}" for i, u in enumerate(sorted(allowed))}
    frame["user_id"] = frame.CustomerID.astype(str).map(profiles)
    # Date/time has no timezone in the UCI source: interpret consistently as UTC
    # for sorting and record that assumption.
    frame["timestamp"] = (pd.to_datetime(frame.InvoiceDate, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().astype("int64")
    frame = frame.sort_values(["timestamp", "StockCode", "user_id"], kind="stable")
    catalog = frame.drop_duplicates("StockCode", keep="first")
    events = frame[["user_id", "StockCode", "timestamp"]].rename(columns={"StockCode": "item_id"})
    events["rating"] = 5.0  # binary positive purchase represented in common rating schema
    items = pd.DataFrame({"item_id": catalog.StockCode, "title": catalog.Description.astype(str),
                          "category": "Retail merchandise", "description": catalog.Description.astype(str),
                          "price": catalog.UnitPrice, "image_url": ""}, columns=ITEM_COLUMNS)
    source = {"kind": "uci_online_retail", "source_url": SOURCE, "doi": "10.24432/C5BW33",
              "license": "CC BY 4.0", "attribution": "Daqing Chen (2015), Online Retail, UCI Machine Learning Repository",
              "input_file": path.name, "source_note": source_note, "raw_rows": raw_rows,
              "valid_purchase_rows": len(frame), "user_fraction": user_fraction, "currency": "GBP",
              "event_type": "completed positive-quantity purchase; rating 5 is an implicit-event encoding",
              "catalog_scope": "first observed product description and price; historically observed products only",
              "timezone_assumption": "naive source time interpreted consistently as UTC"}
    save_data(out, events[EVENT_COLUMNS], items, source)
