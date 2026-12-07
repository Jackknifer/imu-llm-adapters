import argparse
import copy
import csv
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}
PICTURES = {
    "ppt/media/image1.png": ("109", 7106302, 4283921),
    "ppt/media/image2.png": ("111", 7014380, 1501572),
    "ppt/media/image3.png": ("117", 1002959, 1002959),
    "ppt/media/image5.png": ("119", 1002959, 1002959),
    "ppt/media/image6.png": ("110", 6854917, 2255590),
    "ppt/media/image7.png": ("115", 7014380, 5560858),
}
ADJUSTED_SHAPES = {
    "89": (11051033, 9840800),
    "99": (3668700, 6212200),
    "101": (8086466, 5085597),
    "114": (10280391, 638700),
}
RESIZED_IDS = {"89", "99", "101", "109", "114", "115"}
INSET_IDS = {"90", "99", "101"}
QR_LABELS = {"118": "Interactive Demo", "120": "GitHub Code"}
MUTABLE_PARTS = {
    "ppt/slides/slide1.xml",
    "ppt/slides/_rels/slide1.xml.rels",
    "ppt/notesSlides/notesSlide1.xml",
    *PICTURES,
}


def signature(node):
    return (node.tag, tuple(sorted(node.attrib.items())), node.text, tuple(signature(child) for child in node))


def remove_text(node):
    result = copy.deepcopy(node)
    for text in result.findall(".//a:t", NS):
        text.text = None
    tree = result.find("p:cSld/p:spTree", NS)
    for shape in list(tree):
        properties = shape.find(".//p:cNvPr", NS)
        if properties is None:
            continue
        shape_id = properties.attrib["id"]
        if shape_id == "116":
            tree.remove(shape)
        else:
            if shape_id in RESIZED_IDS:
                xfrm = shape.find(".//a:xfrm", NS)
                xfrm.find("a:off", NS).attrib["y"] = "NORMALIZED"
                xfrm.find("a:ext", NS).attrib["cy"] = "NORMALIZED"
            if shape_id in INSET_IDS:
                bpr = shape.find(".//a:bodyPr", NS)
                if bpr is not None:
                    for key in ("lIns", "rIns", "tIns", "bIns"):
                        if key in bpr.attrib:
                            bpr.attrib[key] = "NORMALIZED"
    return result


def verify_pictures(source, output, slide, relationships):
    filled_images = {}
    for shape in slide.findall("p:cSld/p:spTree/p:pic", NS):
        image_id = shape.find("p:blipFill/a:blip", NS).attrib[f"{{{NS['r']}}}embed"]
        target = relationships.find(f"rel:Relationship[@Id='{image_id}']", NS).attrib["Target"]
        image_path = "ppt/" + target.removeprefix("../")
        if image_path not in PICTURES:
            continue
        assert image_path not in filled_images, image_path
        shape_id, cx, cy = PICTURES[image_path]
        assert shape.find("p:nvPicPr/p:cNvPr", NS).attrib["id"] == shape_id, image_path
        frame = shape.find("p:spPr/a:xfrm/a:ext", NS).attrib
        assert (int(frame["cx"]), int(frame["cy"])) == (cx, cy), image_path
        assert source.read(image_path) != output.read(image_path), image_path
        with output.open(image_path) as image_handle, Image.open(image_handle) as image:
            assert image.format == "PNG", image_path
            width, height = image.size
            dpi = image.info["dpi"]
            if shape_id in {"117", "119"}:
                assert (width, height) == (1000, 1000), image_path
                colors = image.convert("RGB").getcolors(maxcolors=2)
                assert colors and {color for _, color in colors} == {(38, 33, 43), (255, 255, 255)}, image_path
        frame_ratio = cx / cy
        effective_dpi = (width * 914400 / cx, height * 914400 / cy)
        assert min(dpi) >= 300 and min(effective_dpi) >= 300, image_path
        assert abs(width - height * frame_ratio) <= 0.5, image_path
        filled_images[image_path] = {
            "shape_id": shape_id,
            "pixels": [width, height],
            "png_dpi": [round(value, 2) for value in dpi],
            "placed_dpi": [round(value, 2) for value in effective_dpi],
            "frame_aspect_ratio": round(frame_ratio, 8),
            "png_aspect_ratio": round(width / height, 8),
        }
    assert set(filled_images) == set(PICTURES), "课程模板图片缺失"
    return filled_images


def verify(path):
    source_path = ROOT / "materials/Poster_LLM.pptx"
    with zipfile.ZipFile(source_path) as source, zipfile.ZipFile(path) as output:
        assert set(source.namelist()) == set(output.namelist()), "PPTX 文件组成发生变化"
        preserved = []
        for name in source.namelist():
            if name not in MUTABLE_PARTS:
                assert source.read(name) == output.read(name), f"模板文件发生变化：{name}"
                preserved.append(name)
        original_slide = ET.fromstring(source.read("ppt/slides/slide1.xml"))
        slide = ET.fromstring(output.read("ppt/slides/slide1.xml"))
        assert signature(remove_text(original_slide)) == signature(remove_text(slide)), "对象、格式、层次或布局发生变化"
        relationships = ET.fromstring(output.read("ppt/slides/_rels/slide1.xml.rels"))
        original_relationships = ET.fromstring(source.read("ppt/slides/_rels/slide1.xml.rels"))
        old_link = original_relationships.find("rel:Relationship[@Id='rId3']", NS)
        new_link = relationships.find("rel:Relationship[@Id='rId3']", NS)
        assert new_link.attrib["Target"] == "https://archive.ics.uci.edu/dataset/240/humanactivityrecognitionusingsmartphones"
        old_link.set("Target", new_link.attrib["Target"])
        assert signature(original_relationships) == signature(relationships), "模板关系发生额外变化"
        filled_images = verify_pictures(source, output, slide, relationships)
        shapes = {shape.find("p:nvSpPr/p:cNvPr", NS).attrib["id"]: shape for shape in slide.findall("p:cSld/p:spTree/p:sp", NS)}
        for shape_id, (expected_y, expected_cy) in ADJUSTED_SHAPES.items():
            xfrm = shapes[shape_id].find("p:spPr/a:xfrm", NS)
            assert (int(xfrm.find("a:off", NS).attrib["y"]), int(xfrm.find("a:ext", NS).attrib["cy"])) == (expected_y, expected_cy), shape_id
        for shape_id, label in QR_LABELS.items():
            assert [node.text for node in shapes[shape_id].findall(".//a:t", NS)] == [label], shape_id
        text = " ".join(node.text or "" for node in slide.findall(".//a:t", NS))
        assert "Huatuo" not in text
        assert "[Your" not in text
        assert "CSC6203" not in text
        assert "You can customize" not in text
        for expected in ["Introduction", "Motivation", "Methodology", "Results", "XUE Yantong", "226040278", "New subjects.", "Text competence.", "Temporal supervision."]:
            assert expected in text, f"缺少模板要求的内容：{expected}"
        with (ROOT / "results.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for mode, expected in [("plain", "0.7997"), ("cross_attention", "0.7935")]:
            values = [float(row["test_macro_f1"]) for row in rows if row["mode"] == mode and row["patch_size"] == "8"]
            assert len(values) == 2
            assert f"{sum(values) / len(values):.4f}" == expected
            assert expected in text
        report = {
            "source": str(source_path),
            "output": str(path),
            "identical_template_parts": len(preserved),
            "template_objects_checked": len(slide.find("p:cSld/p:spTree", NS)) - 1,
            "motivation_body": "three editable paragraphs",
            "qr_labels": QR_LABELS,
            "identical_logo": "ppt/media/image4.png",
            "filled_images": filled_images,
            "native_table_count": len(slide.findall(".//a:tbl", NS)),
        }
        assert report["native_table_count"] == 0
        motivation = shapes["116"]
        assert len(motivation.findall("p:txBody/a:p", NS)) == 3
        assert all(run.attrib["sz"] == "1900" for run in motivation.findall(".//a:rPr", NS))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    arguments = parser.parse_args()
    verify(arguments.path.resolve())
