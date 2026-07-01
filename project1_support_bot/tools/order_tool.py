"""Mock ERP/CRM data — order lookup and product catalog search."""

ORDERS: dict[str, dict] = {
    "ORD-001": {
        "order_id": "ORD-001",
        "customer": "王小明",
        "status": "shipped",
        "items": [{"name": "iPhone 15 Pro 256GB", "qty": 1, "price": 34900}],
        "total": 34900,
        "placed_at": "2025-11-20",
        "shipped_at": "2025-11-22",
        "estimated_delivery": "2025-11-25",
        "tracking_number": "TW1234567890",
        "carrier": "黑貓宅急便",
    },
    "ORD-002": {
        "order_id": "ORD-002",
        "customer": "李美玲",
        "status": "delivered",
        "items": [{"name": "MacBook Air M3 512GB", "qty": 1, "price": 42900}],
        "total": 42900,
        "placed_at": "2025-11-15",
        "shipped_at": "2025-11-16",
        "estimated_delivery": "2025-11-19",
        "delivered_at": "2025-11-18",
        "tracking_number": "TW9876543210",
        "carrier": "新竹貨運",
    },
    "ORD-003": {
        "order_id": "ORD-003",
        "customer": "陳大偉",
        "status": "pending",
        "items": [
            {"name": "AirPods Pro 第二代", "qty": 1, "price": 7490},
            {"name": "Apple MagSafe 充電器 15W", "qty": 2, "price": 990},
        ],
        "total": 9470,
        "placed_at": "2025-11-24",
        "tracking_number": None,
        "carrier": None,
        "note": "付款驗證中",
    },
    "ORD-004": {
        "order_id": "ORD-004",
        "customer": "張淑芬",
        "status": "processing",
        "items": [{"name": "Samsung Galaxy S24 Ultra", "qty": 1, "price": 39900}],
        "total": 39900,
        "placed_at": "2025-11-23",
        "tracking_number": None,
        "carrier": None,
        "note": "倉庫備貨中，預計明日出貨",
    },
    "ORD-005": {
        "order_id": "ORD-005",
        "customer": "林志強",
        "status": "returned",
        "items": [{"name": "Sony WH-1000XM5 無線耳機", "qty": 1, "price": 10900}],
        "total": 10900,
        "placed_at": "2025-11-10",
        "returned_at": "2025-11-18",
        "refund_status": "refunded",
        "refund_amount": 10900,
        "note": "退款已處理完成",
    },
}

PRODUCTS: list[dict] = [
    {"id": "P001", "name": "iPhone 15 Pro 256GB", "category": "smartphones", "brand": "Apple",
     "price": 34900, "in_stock": True, "rating": 4.8,
     "description": "6.1吋 A17 Pro 晶片，鈦金屬，48MP 主鏡頭，USB-C"},
    {"id": "P002", "name": "iPhone 15 128GB", "category": "smartphones", "brand": "Apple",
     "price": 27900, "in_stock": True, "rating": 4.7,
     "description": "6.1吋 A16 Bionic，Dynamic Island，48MP 主鏡頭"},
    {"id": "P003", "name": "Samsung Galaxy S24 Ultra", "category": "smartphones", "brand": "Samsung",
     "price": 39900, "in_stock": True, "rating": 4.7,
     "description": "6.8吋 QHD+ 120Hz AMOLED，Snapdragon 8 Gen 3，S Pen，200MP"},
    {"id": "P004", "name": "Samsung Galaxy A55 5G", "category": "smartphones", "brand": "Samsung",
     "price": 14900, "in_stock": True, "rating": 4.4,
     "description": "6.6吋 120Hz Super AMOLED，IP67，5000mAh，50MP"},
    {"id": "P005", "name": "ASUS ROG Phone 8 Pro", "category": "smartphones", "brand": "ASUS",
     "price": 36900, "in_stock": False, "rating": 4.6,
     "description": "6.78吋 165Hz AMOLED，Snapdragon 8 Gen 3，6000mAh，電競旗艦"},
    {"id": "P006", "name": "MacBook Air M3 256GB", "category": "laptops", "brand": "Apple",
     "price": 37900, "in_stock": True, "rating": 4.9,
     "description": "13.6吋 Liquid Retina，M3 晶片，18小時電池，1.24kg"},
    {"id": "P007", "name": "MacBook Air M3 512GB", "category": "laptops", "brand": "Apple",
     "price": 42900, "in_stock": True, "rating": 4.9,
     "description": "13.6吋 Liquid Retina，M3 晶片，512GB SSD，18小時電池"},
    {"id": "P008", "name": "ASUS Zenbook 14 OLED", "category": "laptops", "brand": "ASUS",
     "price": 32900, "in_stock": True, "rating": 4.6,
     "description": "14吋 2.8K 120Hz OLED，Core Ultra 7，16GB，512GB"},
    {"id": "P009", "name": "Lenovo ThinkPad X1 Carbon Gen 12", "category": "laptops", "brand": "Lenovo",
     "price": 55900, "in_stock": True, "rating": 4.7,
     "description": "14吋，Core Ultra 7，16GB，512GB，MIL-STD-810H，1.12kg"},
    {"id": "P010", "name": "HP Spectre x360 14", "category": "laptops", "brand": "HP",
     "price": 48900, "in_stock": False, "rating": 4.5,
     "description": "14吋 2.8K OLED 觸控翻轉，Core Ultra 7，16GB，1TB"},
    {"id": "P011", "name": "AirPods Pro 第二代", "category": "accessories", "brand": "Apple",
     "price": 7490, "in_stock": True, "rating": 4.8,
     "description": "主動降噪，Adaptive Audio，H2 晶片，MagSafe，IPX4"},
    {"id": "P012", "name": "Sony WH-1000XM5 無線耳機", "category": "accessories", "brand": "Sony",
     "price": 10900, "in_stock": True, "rating": 4.7,
     "description": "頂級降噪，30小時電池，Multipoint 藍牙，快充"},
    {"id": "P013", "name": "Apple MagSafe 充電器 15W", "category": "accessories", "brand": "Apple",
     "price": 990, "in_stock": True, "rating": 4.5,
     "description": "磁吸 15W 快充，適用 iPhone 12+，不含電源供應器"},
    {"id": "P014", "name": "Logitech MX Master 3S 滑鼠", "category": "accessories", "brand": "Logitech",
     "price": 3690, "in_stock": True, "rating": 4.8,
     "description": "8000 DPI，電磁滾輪，70天電池，靜音，人體工學"},
    {"id": "P015", "name": "Samsung 65吋 QLED 4K 電視", "category": "electronics", "brand": "Samsung",
     "price": 32900, "in_stock": True, "rating": 4.6,
     "description": "65吋 Quantum Dot 4K 120Hz，HDMI 2.1，Tizen，遊戲模式"},
]


def lookup_order(order_id: str) -> dict:
    order = ORDERS.get(order_id.upper())
    if not order:
        return {
            "found": False,
            "message": f"找不到訂單 {order_id}，請確認訂單編號是否正確（格式：ORD-XXX）。",
        }
    return {"found": True, **order}


def search_products(query: str, max_price: float | None = None) -> list[dict]:
    query_lower = query.lower()
    results = []
    for p in PRODUCTS:
        if max_price is not None and p["price"] > max_price:
            continue
        searchable = (
            f"{p['name']} {p['category']} {p['brand']} {p['description']}"
        ).lower()
        if any(word in searchable for word in query_lower.split() if len(word) > 1):
            results.append(p)
    # fallback: return top 3 popular products if nothing matched
    return results[:5] if results else PRODUCTS[:3]
