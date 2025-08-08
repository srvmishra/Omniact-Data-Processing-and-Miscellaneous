from pywinauto import Desktop
from pywinauto.uia_element_info import UIAElementInfo
from pywinauto.uia_defines import IUIA
from lxml import etree
from PIL import Image, ImageDraw, ImageFont, ImageGrab
import re
from io import BytesIO
import keyboard
import time
import os
import shutil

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
visible_screen_rects = []

def ns_attr(prefix, key):
    return f"{{{_accessibility_ns_map_windows[prefix]}}}{key}"


def is_partially_within_visible_area(rect):
    for screen_rect in visible_screen_rects:
        if (
            rect.right > screen_rect.left and
            rect.left < screen_rect.right and
            rect.bottom > screen_rect.top and
            rect.top < screen_rect.bottom
        ):
            return True
    return False


def extract_element_info(elem, parent_xml):
    global _id_counter

    node = elem  # elem is already a UIAElementInfo instance
    attribs = {}

    name = node.name or ""
    control_type = node.control_type or ""
    class_name = node.class_name or ""
    try:
        friendly_class_name = node.friendly_class_name or ""
    except AttributeError:
        friendly_class_name = ""
    rect = node.rectangle

    if rect and rect.width() > 0 and rect.height() > 0:
        if not is_partially_within_visible_area(rect):
            return
        left, top, right, bottom = rect.left, rect.top, rect.right, rect.bottom
        attribs[ns_attr("cp", "screencoord")] = str((left, top))
        attribs[ns_attr("cp", "size")] = str((right - left, bottom - top))
    else:
        return

    attribs["name"] = name
    attribs[ns_attr("class", "class")] = str(type(elem).__name__)
    attribs[ns_attr("class", "class_name")] = class_name
    attribs[ns_attr("class", "friendly_class_name")] = friendly_class_name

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
            attribs[ns_attr("st", attr_name)] = str(attr_func())
        except Exception:
            attribs[ns_attr("st", attr_name)] = "unknown"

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
        children = elem.children()
    except Exception:
        children = []

    for child in children:
        try:
            extract_element_info(child, tag)
        except Exception as e:
            print(f"Failed to extract child: {e}")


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


def generate_accessibility_tree_and_image(image_bytes, xml_path):
    global visible_screen_rects
    global _id_counter, _element_records
    _id_counter = 0
    _element_records = []

    root_xml = etree.Element("desktop", nsmap=_accessibility_ns_map_windows)
    from pywinauto.uia_element_info import UIAElementInfo
    from pywinauto.uia_defines import IUIA
    uia = IUIA()
    visible_screen_rects = []
    for w in Desktop(backend="uia").windows():
        try:
            if w.is_visible() and not w.is_minimized():
                visible_screen_rects.append(w.rectangle())
        except Exception:
            continue
    root = UIAElementInfo(uia.iuia.GetRootElement())
    extract_element_info(root, root_xml)

    tree = etree.ElementTree(root_xml)
    tree.write(xml_path, encoding="utf-8", pretty_print=True, xml_declaration=True)

    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    return draw_annotations(img, _element_records)


def clear_directory(path):
    if not os.path.isdir(path):
        raise ValueError(f"'{path}' is not a valid directory.")

    for filename in os.listdir(path):
        file_path = os.path.join(path, filename)

        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.remove(file_path)  # Remove file or symlink
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)  # Remove directory and its contents
        except Exception as e:
            print(f"Failed to delete {file_path}. Reason: {e}")


# Trigger on Enter key to capture screen and accessibility tree
def capture_on_enter():
    counter = 1
    print("Press ENTER to capture screen and accessibility tree (Ctrl+C to exit)...")
    while True:
        keyboard.wait("enter")
        print(f"Capturing screenshot {counter}...")

        screenshot = ImageGrab.grab()
        original_path = os.path.join(original_screenshot_dir, f"{counter}_original.png")
        annotated_path = os.path.join(annotated_screenshot_dir, f"{counter}_annotated.png")
        xml_path = os.path.join(accessibility_tree_dir, f"{counter}_axxytree.xml")

        screenshot.save(original_path)
        print(f"Saved original screenshot as {original_path}")

        buffer = BytesIO()
        screenshot.save(buffer, format="PNG")
        buffer.seek(0)

        annotated_stream = generate_accessibility_tree_and_image(buffer.read(), xml_path)

        with open(annotated_path, "wb") as f:
            f.write(annotated_stream.read())

        print(f"Saved annotated screenshot as {annotated_path} and accessibility tree as {xml_path}")
        counter += 1


# Uncomment below to run directly
if __name__ == "__main__":
    clear_directory(annotated_screenshot_dir)
    clear_directory(original_screenshot_dir)
    clear_directory(accessibility_tree_dir)
    capture_on_enter()
