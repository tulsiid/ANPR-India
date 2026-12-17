from pathlib import Path
import xml.etree.ElementTree as ET
import shutil

# Dataset source folders
IMAGE_DIR = Path(
    r"C:\Users\yvish\Downloads\archive\Indian_Number_Plates\Sample_Images"
)

ANNOTATION_DIR = Path(
    r"C:\Users\yvish\Downloads\archive\Annotations\Annotations"
)

# Output folders inside our project
OUTPUT_IMAGE_DIR = Path("dataset/images")
OUTPUT_LABEL_DIR = Path("dataset/labels")

OUTPUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_LABEL_DIR.mkdir(parents=True, exist_ok=True)

processed = 0
skipped = 0

for xml_file in ANNOTATION_DIR.glob("*.xml"):

    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()

        # Get image filename
        filename = root.findtext("filename")

        if not filename:
            print(f"Skipping {xml_file.name}: filename missing")
            skipped += 1
            continue

        image_file = IMAGE_DIR / filename

        # Check image exists
        if not image_file.exists():
            print(f"Skipping {xml_file.name}: image not found")
            skipped += 1
            continue

        # Get image dimensions
        size = root.find("size")

        image_width = float(size.findtext("width"))
        image_height = float(size.findtext("height"))

        yolo_annotations = []

        # Process every object
        for obj in root.findall("object"):

            class_name = obj.findtext("name")

            # Our only class
            if class_name != "number_plate":
                continue

            bbox = obj.find("bndbox")

            xmin = float(bbox.findtext("xmin"))
            ymin = float(bbox.findtext("ymin"))
            xmax = float(bbox.findtext("xmax"))
            ymax = float(bbox.findtext("ymax"))

            # Convert Pascal VOC coordinates to YOLO format
            x_center = ((xmin + xmax) / 2) / image_width
            y_center = ((ymin + ymax) / 2) / image_height

            width = (xmax - xmin) / image_width
            height = (ymax - ymin) / image_height

            # YOLO:
            # class_id x_center y_center width height
            annotation = (
                f"0 {x_center:.6f} {y_center:.6f} "
                f"{width:.6f} {height:.6f}"
            )

            yolo_annotations.append(annotation)

        if not yolo_annotations:
            print(f"Skipping {xml_file.name}: no number_plate")
            skipped += 1
            continue

        # Create label file
        label_file = OUTPUT_LABEL_DIR / f"{xml_file.stem}.txt"

        with open(label_file, "w") as f:
            f.write("\n".join(yolo_annotations))

        # Copy corresponding image
        shutil.copy2(
            image_file,
            OUTPUT_IMAGE_DIR / image_file.name
        )

        processed += 1

        print(f"Converted: {image_file.name}")

    except Exception as e:
        print(f"Error processing {xml_file.name}: {e}")
        skipped += 1


print("\n========== CONVERSION COMPLETE ==========")
print(f"Images processed : {processed}")
print(f"Images skipped   : {skipped}")
print(
    f"Images output    : "
    f"{len(list(OUTPUT_IMAGE_DIR.glob('*.jpg')))}"
)
print(
    f"Labels output    : "
    f"{len(list(OUTPUT_LABEL_DIR.glob('*.txt')))}"
)