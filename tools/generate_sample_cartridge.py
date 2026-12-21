#!/usr/bin/env python3
"""Generate the sample html-web-v1.pcart into app assets.

The repository root keeps the legacy html-web-v1.pcart (old manifest /
prompts shape and a `docs` FTS table). This script reorganizes its
entries into the current cartridge format (manifest.json with hashes,
prompts.json with code_generation.template, and a knowledge table with
knowledge_fts) that CartridgeManager can load, and writes the result to
app assets. The cartridge contents are licensed under Apache-2.0, the
same as the app; a LICENSE.txt stating this is bundled inside the
.pcart. If the legacy file is missing, a small built-in sample is used.

The workflow step should run: python3 tools/generate_sample_cartridge.py
"""
import hashlib
import json
import os
import sqlite3
import tempfile
import zipfile

ASSETS_DIR = "app/src/main/assets"
LEGACY_PCART_PATH = "html-web-v1.pcart"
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
     "PocketCartridgeAI sample", "Apache-2.0"),
    (2, "CSS flex Flexboxレイアウト",
     ".container {\n  display: flex;\n  justify-content: space-between;\n"
     "  align-items: center;\n  gap: 16px;\n}",
     "PocketCartridgeAI sample", "Apache-2.0"),
    (3, "HTML button ボタン要素",
     "<button type=\"button\" class=\"primary-btn\">クリック</button>",
     "PocketCartridgeAI sample", "Apache-2.0"),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


LICENSE_TEXT = """HTML & Web cartridge (html-web-v1)
Copyright 2026 tan3denti

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""


def load_legacy_entries():
    """Read (title, tags, content) rows from the legacy root cartridge."""
    if not os.path.isfile(LEGACY_PCART_PATH):
        return None
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(LEGACY_PCART_PATH) as zf:
            zf.extract("knowledge.db", tmp)
        conn = sqlite3.connect(os.path.join(tmp, "knowledge.db"))
        try:
            rows = conn.execute(
                "SELECT title, tags, content FROM docs ORDER BY rowid"
            ).fetchall()
        finally:
            conn.close()
    if not rows:
        return None
    return [
        (index + 1, title, content, tags, "Apache-2.0")
        for index, (title, tags, content) in enumerate(rows)
    ]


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
        entries = load_legacy_entries() or ENTRIES
        cur.executemany("INSERT INTO knowledge VALUES (?, ?, ?, ?, ?)", entries)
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
            "license": "Apache-2.0",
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
            zf.writestr("LICENSE.txt", LICENSE_TEXT)
    print("Generated:", PCART_PATH)


if __name__ == "__main__":
    main()
