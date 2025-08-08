from pywinauto import Desktop
from pywinauto.uia_element_info import UIAElementInfo
from lxml import etree
from PIL import Image, ImageDraw, ImageFont, ImageGrab
import re
from io import BytesIO
import keyboard
import time
import os

annotated_screenshot_dir = './som_annotated_screenshots/'
original_screenshot_dir = './original_screenshots/'
accessibility_tree_dir = './accessibility_trees/'

_accessibility_ns_map_windows = {
    "st": "https://accessibility.windows.example.org/ns/state",
    "attr": "https://accessibility.windows.example.org/ns/attributes",
    "cp": "https://accessibility.windows.example.org/ns/component",
    "doc": "https://accessibility.windows.example.org/ns/document",
    "docattr": "https://accessibility.windows.example.org/ns/document/attributes",
    "txt": "https://accessibility.windows.example.org/ns/text",
    "val": "https://accessibility.windows.example.org/ns/value",
    "act": "https://accessibility.windows.example.org/ns/action",
    "class": "https://accessibility.windows.example.org/ns/class",
}

_id_counter = 0
_element_records = []


def extract_element_info(elem, parent_xml):
    global _id_counter

    # node = UIAElementInfo(elem.element)
    node = elem
    attribs = {}

    name = node.name or ""
    control_type = node.control_type or ""
    class_name = node.class_name or ""
    friendly_class_name = node.friendly_class_name or ""
    rect = node.rectangle

    if rect and rect.width() > 0 and rect.height() > 0:
        left, top, right, bottom = rect.left, rect.top, rect.right, rect.bottom
        attribs["cp:screencoord"] = str((left, top))
        attribs["cp:size"] = str((right - left, bottom - top))
    else:
        return

    attribs["name"] = name
    attribs["class:class"] = str(type(elem).__name__)
    attribs["class:class_name"] = class_name
    attribs["class:friendly_class_name"] = friendly_class_name

    for attr_name, attr_func in [
        ("enabled", lambda: node.is_enabled()),
        ("visible", lambda: node.is_visible()),
        ("minimized", lambda: node.is_minimized()),
        ("maximized", lambda: node.is_maximized()),
        ("normal", lambda: node.is_normal()),
        ("unicode", lambda: node.is_unicode()),
        ("collapsed", lambda: node.is_collapsed()),
        ("checkable", lambda: node.is_checkable()),
        ("checked", lambda: node.is_checked()),
        ("focused", lambda: node.is_focused()),
        ("keyboard_focused", lambda: node.is_keyboard_focused()),
        ("selected", lambda: node.is_selected()),
        ("selection_required", lambda: node.is_selection_required()),
        ("pressable", lambda: node.is_pressable()),
        ("pressed", lambda: node.is_pressed()),
        ("expanded", lambda: node.is_expanded()),
        ("editable", lambda: node.is_editable()),
        ("has_keyboard_focus", lambda: node.has_keyboard_focus()),
        ("is_keyboard_focusable", lambda: node.is_keyboard_focusable()),
    ]:
        try:
            attribs[f"st:{attr_name}"] = str(attr_func())
        except Exception:
            attribs[f"st:{attr_name}"] = "unknown"

    _id_counter += 1
    attribs["id"] = str(_id_counter)

    tag_name = re.sub(r"[^a-zA-Z0-9]+", "_", friendly_class_name.lower() or class_name.lower() or control_type.lower() or "unknown")
    tag = etree.SubElement(parent_xml, tag_name, attrib=attribs)

    _element_records.append({
        "id": _id_counter,
        "name": name,
        "bbox": (left, top, right, bottom)
    })

    try:
        for child in elem.children():
            extract_element_info(child, tag)
    except Exception:
        pass


def draw_annotations(img, elements):
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    for el in elements:
        left, top, right, bottom = el["bbox"]
        draw.rectangle([left, top, right, bottom], outline="red", width=2)
        draw.text((left + 2, top + 2), str(el["id"]), fill="red", font=font)

    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def generate_accessibility_tree_and_image(image_bytes):
    global _id_counter, _element_records
    _id_counter = 0
    _element_records = []

    root_xml = etree.Element("desktop", nsmap=_accessibility_ns_map_windows)
    desktop = Desktop(backend="uia")
    root = desktop.window()
    extract_element_info(root, root_xml)

    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    return draw_annotations(img, _element_records)


# Trigger on Enter key to capture screen and accessibility tree
def capture_on_enter():
    counter = 1
    print("Press ENTER to capture screen and accessibility tree (Ctrl+C to exit)...")
    while True:
        keyboard.wait("enter")
        print(f"Capturing screenshot {counter}...")

        screenshot = ImageGrab.grab()
        buffer = BytesIO()
        screenshot.save(buffer, format="PNG")
        buffer.seek(0)

        annotated_stream = generate_accessibility_tree_and_image(buffer.read())

        with open(f"{counter}.png", "wb") as f:
            f.write(annotated_stream.read())

        print(f"Saved annotated screenshot as {counter}.png")
        counter += 1


# Uncomment below to run directly
if __name__ == "__main__":
    capture_on_enter()
