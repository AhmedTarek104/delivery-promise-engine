"""Load one row per delivered or in-flight order from the Olist SQLite database."""
import sqlite3

import numpy as np
import pandas as pd

ORDER_SQL = """
SELECT o.order_id, o.order_status, o.order_purchase_timestamp AS purchased,
       o.order_delivered_carrier_date AS shipped,
       o.order_delivered_customer_date AS delivered,
       o.order_estimated_delivery_date AS olist_date,
       c.customer_state, c.customer_zip_code_prefix AS customer_zip
FROM orders o JOIN customers c ON c.customer_id = o.customer_id
WHERE o.order_status NOT IN ('canceled', 'unavailable')
"""

ITEM_SQL = """
SELECT i.order_id, i.order_item_id, i.seller_id, i.price, i.freight_value,
       s.seller_state, s.seller_zip_code_prefix AS seller_zip,
       p.product_category_name AS category, p.product_weight_g AS weight_g,
       p.product_length_cm * p.product_height_cm * p.product_width_cm AS volume_cm3
FROM order_items i
JOIN sellers s ON s.seller_id = i.seller_id
LEFT JOIN products p ON p.product_id = i.product_id
"""

GEO_SQL = """
SELECT geolocation_zip_code_prefix AS zip, AVG(geolocation_lat) AS lat, AVG(geolocation_lng) AS lng
FROM geolocation
WHERE geolocation_lat BETWEEN -34 AND 6 AND geolocation_lng BETWEEN -74 AND -34
GROUP BY geolocation_zip_code_prefix
"""


def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = (np.radians(v) for v in (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def load_orders(db_path):
    """Return orders with item, seller, distance and timing columns, sorted by purchase time."""
    uri = f"file:{db_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as con:
        orders = pd.read_sql_query(ORDER_SQL, con)
        items = pd.read_sql_query(ITEM_SQL, con)
        geo = pd.read_sql_query(GEO_SQL, con)

    for col in ("purchased", "shipped", "delivered", "olist_date"):
        orders[col] = pd.to_datetime(orders[col])

    items = items.sort_values(["order_id", "order_item_id"])
    per_order = items.groupby("order_id").agg(
        seller_id=("seller_id", "first"), seller_state=("seller_state", "first"),
        seller_zip=("seller_zip", "first"), category=("category", "first"),
        n_items=("seller_id", "size"), n_sellers=("seller_id", "nunique"),
        price=("price", "sum"), freight=("freight_value", "sum"),
        weight_g=("weight_g", "sum"), volume_cm3=("volume_cm3", "sum"),
    ).reset_index()

    df = orders.merge(per_order, on="order_id")
    for side in ("customer", "seller"):
        df = df.merge(geo.rename(columns={"zip": f"{side}_zip", "lat": f"{side}_lat", "lng": f"{side}_lng"}),
                      on=f"{side}_zip", how="left")
    df["distance_km"] = haversine_km(df.seller_lat, df.seller_lng, df.customer_lat, df.customer_lng)
    df["route"] = df.seller_state + ">" + df.customer_state

    df["day"] = df.purchased.dt.normalize()
    # Promises are calendar dates, so everything is measured in whole calendar days.
    df["actual_days"] = (df.delivered.dt.normalize() - df.day).dt.days
    df["olist_days"] = (df.olist_date.dt.normalize() - df.day).dt.days
    # A handful of rows have impossible timestamps.
    bad = (df.delivered < df.shipped) | (df.shipped < df.purchased) | (df.actual_days < 0)
    df = df[~bad & ~((df.order_status == "delivered") & df.delivered.isna())]
    return df.sort_values(["purchased", "order_id"]).reset_index(drop=True)
