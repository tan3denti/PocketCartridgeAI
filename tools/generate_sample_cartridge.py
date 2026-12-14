#!/usr/bin/env python3
"""Generate the sample html-web-v1.pcart into app assets.

This replaces the inline Python that used to live in
.github/workflows/build.yml, so the sample cartridge prompt can be
edited in a normal file instead of inside the workflow YAML.
The workflow step should run: python3 tools/generate_sample_cartridge.py
"""
import hashlib
import json
import os
import sqlite3
import tempfile
import zipfile

ASSETS_DIR = "app/src/main/assets"
os.makedirs(ASSETS_DIR, exist_ok=True)
PCART_PATH = os.path.join(ASSETS_DIR, "html-web-v1.pcart")

PROMPT_TEMPLATE = (
    "以下の参考情報をもとに、質問に答えてください。\n"
    "情報が不足していても、一般的な近似値で仮定を明示して答えを出してください。"
    "「計算できません」だけで終わらせないでください。\n"
    "計算が必要な場合は、単位換算を含めた計算手順を短いPython風の疑似コードで書いてから、"
    "最終的な答えを示してください。\n\n"
    "【リクエスト】\n{{user_request}}\n\n"
    "【参考情報】\n{{knowledge}}"
)

ENTRIES = [
    (1, "HTML form フォームの基本",
     "<form action=\"/submit\" method=\"post\">\n  <label for=\"name\">名前:</label>\n"
     "  <input type=\"text\" id=\"name\" name=\"name\" required>\n"
     "  <button type=\"submit\">送信</button>\n</form>",
     "MDN Web Docs 概要", "CC-BY-SA 2.5"),
    (2, "CSS flex Flexboxレイアウト",
     ".container {\n  display: flex;\n  justify-content: space-between;\n"
     "  align-items: center;\n  gap: 16px;\n}",
     "CSS Layout Guide", "MIT"),
    (3, "HTML button ボタン要素",
     "<button type=\"button\" class=\"primary-btn\">クリック</button>",
     "HTML Standard Reference", "CC0"),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        prompts_path = os.path.join(tmp, "prompts.json")
        db_path = os.path.join(tmp, "knowledge.db")
        manifest_path = os.path.join(tmp, "manifest.json")

        prompts_data = {"code_generation": {"template": PROMPT_TEMPLATE}}
        with open(prompts_path, "w", encoding="utf-8") as f:
            json.dump(prompts_data, f, ensure_ascii=False, indent=2)

        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE knowledge (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT NOT NULL,
                license TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE VIRTUAL TABLE knowledge_fts USING fts5(
                title, content, content='knowledge', content_rowid='id'
            )
        """)
        cur.executemany("INSERT INTO knowledge VALUES (?, ?, ?, ?, ?)", ENTRIES)
        cur.execute("INSERT INTO knowledge_fts(knowledge_fts) VALUES('rebuild')")
        conn.commit()
        conn.close()

        manifest_data = {
            "cartridge_id": "html-web-v1",
            "name": "HTML & Web コーディング基礎 v1",
            "version": "1.0.0",
            "compatible_base_models": ["gemma-4-e2b"],
            "languages": ["html", "css"],
            "frameworks": ["vanilla"],
            "hashes": {
                "prompts": sha256_file(prompts_path),
                "knowledge_db": sha256_file(db_path),
            },
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, ensure_ascii=False, indent=2)

        with zipfile.ZipFile(PCART_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(manifest_path, "manifest.json")
            zf.write(prompts_path, "prompts.json")
            zf.write(db_path, "knowledge.db")
    print("Generated:", PCART_PATH)


if __name__ == "__main__":
    main()
