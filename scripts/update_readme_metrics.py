"""Perbarui tabel metrik pada README.md secara otomatis dari models/evaluation_metrics.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
METRICS_PATH = BASE_DIR / "models" / "evaluation_metrics.json"
README_PATH = BASE_DIR / "README.md"


def main() -> None:
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"File {METRICS_PATH} tidak ditemukan. Ekstrak uap_artifacts.zip dari Colab terlebih dahulu."
        )

    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    m_cnn = data["models"]["custom_cnn"]
    m_mob = data["models"]["mobilenetv2"]

    table_md = "\n".join(
        [
            "<!-- METRICS_TABLE_START -->",
            "| Model | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Test Loss | Total Params | Ukuran (MB) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| {m_cnn['display_name']} | **{m_cnn['test_accuracy']*100:.2f}%** | {m_cnn['precision_macro']*100:.2f}% | {m_cnn['recall_macro']*100:.2f}% | {m_cnn['f1_macro']*100:.2f}% | {m_cnn['test_loss']:.4f} | {m_cnn['total_params']:,} | {m_cnn['size_mb']} |",
            f"| {m_mob['display_name']} | **{m_mob['test_accuracy']*100:.2f}%** | {m_mob['precision_macro']*100:.2f}% | {m_mob['recall_macro']*100:.2f}% | {m_mob['f1_macro']*100:.2f}% | {m_mob['test_loss']:.4f} | {m_mob['total_params']:,} | {m_mob['size_mb']} |",
            "",
            "![Perbandingan Model](assets/model_comparison.png)",
            "<!-- METRICS_TABLE_END -->",
        ]
    )

    readme_text = README_PATH.read_text(encoding="utf-8")
    updated = re.sub(
        r"<!-- METRICS_TABLE_START -->.*?<!-- METRICS_TABLE_END -->",
        table_md,
        readme_text,
        flags=re.DOTALL,
    )
    README_PATH.write_text(updated, encoding="utf-8")
    print("README.md berhasil diperbarui dengan hasil evaluasi asli!")


if __name__ == "__main__":
    main()
