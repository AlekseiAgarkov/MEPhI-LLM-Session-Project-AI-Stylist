import re


def clean_text(s):
    if not isinstance(s, str):
        return ''
    s = s.lower()
    s = re.sub(r'[^a-zа-яё0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def build_doc(row):
    annotate = lambda text, annotation: text + annotation if text else text
    color = ",".join([annotate(clean_text(i), " цвет") for i in (row.get('color', []) or [])])
    length = ",".join(["длина " + clean_text(i) for i in (row.get('length', []) or [])])
    material = ",".join([f"материал {clean_text(i)}" for i in (row.get('material', []) or [])])
    item_type = clean_text(row.get('subject', "") or "")
    item_type = f"изделие {item_type}" if item_type or item_type.lower() != "новинки" else ""

    parts = [
        str(row.get('title', '') or ''),
        str(row.get('description', '') or ''),
        str(row.get('category', '') or '')
    ]

    return clean_text(' '.join(parts)) + " " + color + " " + length + " " + material + " " + item_type
