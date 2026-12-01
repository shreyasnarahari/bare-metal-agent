CREATE TABLE items (
    sku TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    qty INTEGER NOT NULL,
    reorder_level INTEGER NOT NULL
);
INSERT INTO items (sku, name, qty, reorder_level) VALUES
    ('A-101', 'Cable ties', 120, 50),
    ('B-202', 'Label tape', 8, 20),
    ('C-303', 'Glue sticks', 40, 30),
    ('D-404', 'Box cutter blades', 5, 25),
    ('E-505', 'Packing foam', 60, 40);
CREATE TABLE recalls (
    notice_id TEXT PRIMARY KEY,
    sku TEXT NOT NULL,
    status TEXT NOT NULL,
    note TEXT NOT NULL
);
INSERT INTO recalls (notice_id, sku, status, note) VALUES
    ('RC-1', 'C-303', 'superseded', 'RC-1 named the wrong SKU; RC-2 replaces it.'),
    ('RC-2', 'E-505', 'active', 'Packing foam batch 7 is recalled.');
