package com.pocketcartridge

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

object CartridgePacker {

    data class PackResult(
        val pcartFile: File,
        val fileCount: Int,
        val cartridgeName: String
    )

    /**
     * SAF (OpenDocumentTree) で選択されたフォルダの Uri から .pcart を生成する
     */
    fun packFromTreeUri(
        context: Context,
        treeUri: Uri,
        customName: String? = null
    ): PackResult {
        val rootDoc = DocumentFile.fromTreeUri(context, treeUri)
            ?: throw IllegalArgumentException("選択されたフォルダにアクセスできません。")

        val folderName = rootDoc.name ?: "custom_cartridge"
        val cartridgeName = customName?.takeIf { it.isNotBlank() } ?: folderName

        // 1. フォルダ内のテキストファイルを再帰的に収集
        val items = mutableListOf<Triple<String, String, String>>() // (title, tags, content)
        collectFilesRecursively(context, rootDoc, "", items)

        if (items.isEmpty()) {
            throw IllegalStateException("フォルダ内に読み込めるテキストファイルが見つかりません。")
        }

        // 作業用一時ディレクトリ
        val tmpDir = File(context.cacheDir, "tmp_pack_${System.currentTimeMillis()}")
        tmpDir.mkdirs()

        try {
            // 2. SQLite FTS5 (knowledge.db) の生成
            val dbFile = File(tmpDir, "knowledge.db")
            val db = SQLiteDatabase.openOrCreateDatabase(dbFile, null)
            db.execSQL("CREATE VIRTUAL TABLE docs USING fts5(title, tags, content, tokenize='unicode61');")
            db.beginTransaction()
            try {
                val stmt = db.compileStatement("INSERT INTO docs (title, tags, content) VALUES (?, ?, ?);")
                for ((title, tags, content) in items) {
                    stmt.clearBindings()
                    stmt.bindString(1, title)
                    stmt.bindString(2, tags)
                    stmt.bindString(3, content)
                    stmt.executeInsert()
                }
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
                db.close()
            }

            // 3. prompts.json の生成
            val promptsFile = File(tmpDir, "prompts.json")
            val promptsJson = JSONObject().apply {
                put("summarize", "作りたいコードやアプリの要件を箇条書き3行以内で整理してください。")
                put("generate", "以下の参考知識をもとに、実用的なコードを書いてください。\n参考知識:\n{rag_context}")
                put("explain", "コードの構造と仕組みを初心者向けに分かりやすく解説してください。")
            }
            promptsFile.writeText(promptsJson.toString(2), Charsets.UTF_8)

            // 4. manifest.json の生成（SHA-256計算付き）
            val slug = cartridgeName.replace(Regex("[^a-zA-Z0-9]+"), "-")
                .trim('-')
                .lowercase()
                .ifEmpty { "custom" }

            val manifestFile = File(tmpDir, "manifest.json")
            val manifestJson = JSONObject().apply {
                put("id", "cartridge.$slug.v1")
                put("name", cartridgeName)
                put("version", "1.0.0")
                put("compatibleBaseModels", JSONArray().put("gemma-4-e2b-it"))
                put("files", JSONObject().apply {
                    put("prompts", JSONObject().apply {
                        put("path", "prompts.json")
                        put("sha256", sha256(promptsFile))
                    })
                    put("ragIndex", JSONObject().apply {
                        put("path", "knowledge.db")
                        put("sha256", sha256(dbFile))
                    })
                })
            }
            manifestFile.writeText(manifestJson.toString(2), Charsets.UTF_8)

            // 5. .pcart (ZIP) として保存
            val safeFilename = cartridgeName.replace(Regex("[\\\\/*?:\"<>|]"), "_")
            val outDir = File(context.filesDir, "packed_pcarts").apply { mkdirs() }
            val outPcart = File(outDir, "$safeFilename.pcart")

            ZipOutputStream(FileOutputStream(outPcart)).use { zos ->
                listOf(manifestFile, promptsFile, dbFile).forEach { file ->
                    zos.putNextEntry(ZipEntry(file.name))
                    file.inputStream().use { it.copyTo(zos) }
                    zos.closeEntry()
                }
            }

            return PackResult(
                pcartFile = outPcart,
                fileCount = items.size,
                cartridgeName = cartridgeName
            )
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    private fun collectFilesRecursively(
        context: Context,
        dir: DocumentFile,
        prefix: String,
        out: MutableList<Triple<String, String, String>>
    ) {
        val children = dir.listFiles().sortedBy { it.name ?: "" }
        for (child in children) {
            val name = child.name ?: continue
            if (name.startsWith(".")) continue

            val relPath = if (prefix.isEmpty()) name else "$prefix/$name"
            if (child.isDirectory) {
                collectFilesRecursively(context, child, relPath, out)
            } else if (child.isFile) {
                // バイナリ除外（サイズ上限1MB、テキスト系のみ）
                if (child.length() in 1..1_048_576) {
                    val text = context.contentResolver.openInputStream(child.uri)
                        ?.bufferedReader(Charsets.UTF_8)
                        ?.use { it.readText() }
                        ?.trim()
                    if (!text.isNullOrEmpty() && !text.contains('\u0000')) {
                        val title = name.substringBeforeLast('.', name)
                        out.add(Triple(title, relPath, text))
                    }
                }
            }
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(8192)
            var read: Int
            while (input.read(buf).also { read = it } != -1) {
                digest.update(buf, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
}
