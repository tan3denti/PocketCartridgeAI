cat << 'EOF' > $PREFIX/bin/pack-html
#!/usr/bin/env python3
import os, json, sqlite3, hashlib, zipfile, shutil, re

BASE_DIR = os.path.expanduser("~/storage/downloads")
TMP_DIR = os.path.expanduser("~/tmp_pack_html")
os.makedirs(BASE_DIR, exist_ok=True)

# 1. ダウンロードフォルダ内のサブフォルダ一覧を取得
folders = sorted([
    d for d in os.listdir(BASE_DIR)
    if os.path.isdir(os.path.join(BASE_DIR, d)) and not d.startswith(".")
])

if not folders:
    print(f"ダウンロードフォルダ（{BASE_DIR}）の中にフォルダが見つかりません。")
    print("先に知識ファイルを入れたフォルダを作成してください。")
    exit()

print("=== 読み込むフォルダを選んでください ===")
for i, folder in enumerate(folders, 1):
    print(f"  [{i}] {folder}")

# 2. フォルダ選択
while True:
    choice = input("\n番号を入力 (キャンセルは q): ").strip()
    if choice.lower() == "q":
        print("キャンセルしました。")
        exit()
    if choice.isdigit() and 1 <= int(choice) <= len(folders):
        selected_folder = folders[int(choice) - 1]
        break
    print("正しい番号を入力してください。")

IN_DIR = os.path.join(BASE_DIR, selected_folder)

# 3. カートリッジ名の入力（空欄ならフォルダ名をそのまま使用）
default_name = selected_folder
cartridge_name = input(f"\nカートリッジ名を入力 (空欄なら「{default_name}」): ").strip()
if not cartridge_name:
    cartridge_name = default_name

# ファイル名に使えない記号を置換して出力パスを決定
safe_filename = re.sub(r'[\\/*?:"<>|]', "_", cartridge_name)
OUT_FILE = os.path.join(BASE_DIR, f"{safe_filename}.pcart")

# ID用に英数字以外をハイフンに変換（日本語のみの場合はフォルダ名やランダム英数字にフォールバック）
slug = re.sub(r'[^a-zA-Z0-9]+', '-', cartridge_name).strip('-').lower()
if not slug:
    slug = re.sub(r'[^a-zA-Z0-9]+', '-', selected_folder).strip('-').lower() or "custom"
cartridge_id = f"cartridge.{slug}.v1"

# 4. ファイルの読み込み（サブフォルダ対応）
items = []
for root, dirs, files in os.walk(IN_DIR):
    dirs[:] = [d for d in sorted(dirs) if not d.startswith(".")]
    for fn in sorted(files):
        if fn.startswith("."):
            continue
        path = os.path.join(root, fn)
        rel_path = os.path.relpath(path, IN_DIR)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            title = os.path.splitext(fn)[0]
            items.append((title, rel_path, f.read().strip()))

if not items:
    print(f"\nエラー: 「{selected_folder}」の中にファイルが入っていません！")
    exit()

# 5. SQLiteデータベース・JSON・ZIP作成
os.makedirs(TMP_DIR, exist_ok=True)
db_path = os.path.join(TMP_DIR, "knowledge.db")
if os.path.exists(db_path):
    os.remove(db_path)

conn = sqlite3.connect(db_path)
conn.execute("CREATE VIRTUAL TABLE docs USING fts5(title, tags, content, tokenize='unicode61');")
conn.executemany("INSERT INTO docs VALUES (?, ?, ?);", items)
conn.commit()
conn.close()

prompts_path = os.path.join(TMP_DIR, "prompts.json")
with open(prompts_path, "w", encoding="utf-8") as f:
    json.dump({
        "summarize": "作りたいWeb画面やアプリの要件を箇条書き3行以内で整理してください。",
        "generate": "以下の参考知識をもとに、1ファイルでそのままブラウザで動くHTML/CSS/JSコードを書いてください。\n参考知識:\n{rag_context}",
        "explain": "HTML構造とCSS/JavaScriptの仕組みを初心者向けに解説してください。"
    }, f, ensure_ascii=False, indent=2)

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
manifest_path = os.path.join(TMP_DIR, "manifest.json")
with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump({
        "id": cartridge_id,
        "name": cartridge_name,
        "version": "1.0.0",
        "compatibleBaseModels": ["gemma-4-e2b-it"],
        "files": {
            "prompts": {"path": "prompts.json", "sha256": sha(prompts_path)},
            "ragIndex": {"path": "knowledge.db", "sha256": sha(db_path)}
        }
    }, f, ensure_ascii=False, indent=2)

with zipfile.ZipFile(OUT_FILE, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(manifest_path, "manifest.json")
    zf.write(prompts_path, "prompts.json")
    zf.write(db_path, "knowledge.db")

shutil.rmtree(TMP_DIR)
print(f"\n完了！ {len(items)} 個のファイルから「{os.path.basename(OUT_FILE)}」を作りました！")
EOF
chmod +x $PREFIX/bin/pack-html
