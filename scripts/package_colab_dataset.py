from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Package YOLO dataset and Colab notebook into a zip archive.")
    parser.add_argument("--dataset", default="dataset/warehouse_yolo")
    parser.add_argument("--notebook", default="notebooks/train_yolo11_anylogic_colab.ipynb")
    parser.add_argument("--readme", default="COLAB_TRAINING_README.md")
    parser.add_argument("--output", default="output/colab/warehouse_yolo_colab_package.zip")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset_dir = Path(args.dataset)
    notebook_path = Path(args.notebook)
    readme_path = Path(args.readme)
    output_path = Path(args.output)
    package_root = output_path.parent / "warehouse_yolo_colab_package"

    if not dataset_dir.exists():
        raise SystemExit(f"Dataset not found: {dataset_dir}")
    if not notebook_path.exists():
        raise SystemExit(f"Notebook not found: {notebook_path}")
    if not readme_path.exists():
        raise SystemExit(f"README not found: {readme_path}")

    if package_root.exists():
        shutil.rmtree(package_root, ignore_errors=True)
        if package_root.exists():
            raise SystemExit(f"Could not remove temporary package folder: {package_root}")

    (package_root / "dataset").mkdir(parents=True)
    shutil.copytree(dataset_dir, package_root / "dataset" / "warehouse_yolo")
    shutil.copy2(notebook_path, package_root / notebook_path.name)
    shutil.copy2(readme_path, package_root / readme_path.name)

    if output_path.exists():
        output_path.unlink()

    for ds_store in package_root.rglob(".DS_Store"):
        ds_store.unlink()

    shutil.make_archive(str(output_path.with_suffix("")), "zip", package_root)
    print(f"Created: {output_path}")


if __name__ == "__main__":
    main()
