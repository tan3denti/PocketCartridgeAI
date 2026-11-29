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
        val items = mutableListOf<Triple<String, String, String>>() // (title, relPath, content)
        collectFilesRecursively(context, rootDoc, "", items)

        if (items.isEmpty()) {
            throw IllegalStateException("フォルダ内に読み込めるテキストファイルが見つかりません。")
        }

        val tmpDir = File(context.cacheDir, "tmp_pack_${System.currentTimeMillis()}").apply { mkdirs() }

        try {
            // 2. CartridgeManager.kt 完全準拠の SQLite (knowledge + knowledge_fts) を生成
            val dbFile = File(tmpDir, "knowledge.db")
            val db = SQLiteDatabase.openOrCreateDatabase(dbFile, null)
            db.execSQL(
                """
                CREATE TABLE knowledge (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    license TEXT NOT NULL
                );
                """.trimIndent()
            )
            db.execSQL(
                """
                CREATE VIRTUAL TABLE knowledge_fts USING fts5(
                    title,
                    content,
                    content='knowledge',
                    content_rowid='id',
                    tokenize='unicode61'
                );
                """.trimIndent()
            )

            db.beginTransaction()
            try {
                val insertKnowledge = db.compileStatement(
                    "INSERT INTO knowledge (title, content, source, license) VALUES (?, ?, ?, ?);"
                )
                val insertFts = db.compileStatement(
                    "INSERT INTO knowledge_fts (rowid, title, content) VALUES (?, ?, ?);"
                )

                for ((title, relPath, content) in items) {
                    insertKnowledge.clearBindings()
                    insertKnowledge.bindString(1, title)
                    insertKnowledge.bindString(2, content)
                    insertKnowledge.bindString(3, relPath)
                    insertKnowledge.bindString(4, "Local User Knowledge")
                    val rowId = insertKnowledge.executeInsert()

                    insertFts.clearBindings()
                    insertFts.bindLong(1, rowId)
                    insertFts.bindString(2, title)
                    insertFts.bindString(3, content)
                    insertFts.executeInsert()
                }
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
                db.close()
            }

            // 3. CartridgeManager.kt 完全準拠の prompts.json を生成
            val promptsFile = File(tmpDir, "prompts.json")
            val promptsJson = JSONObject().apply {
                put("code_generation", JSONObject().apply {
                    put(
                        "template",
                        "以下の参考知識をもとに、実用的なコードを生成してください。\n\nリクエスト:\n{{user_request}}\n\n参考情報:\n{{knowledge}}"
                    )
                })
            }
            promptsFile.writeText(promptsJson.toString(2), Charsets.UTF_8)

            // 4. CartridgeManager.kt 完全準拠の manifest.json を生成
            val slug = cartridgeName.replace(Regex("[^a-zA-Z0-9]+"), "-")
                .trim('-')
                .lowercase()
                .ifEmpty { "custom" }

            val manifestFile = File(tmpDir, "manifest.json")
            val manifestJson = JSONObject().apply {
                put("cartridge_id", "cartridge.$slug.v1")
                put("name", cartridgeName)
                put("version", "1.0.0")
                put("compatible_base_models", JSONArray().put("gemma-4-e2b-it"))
                put("languages", JSONArray().put("ja").put("en"))
                put("frameworks", JSONArray().put("general"))
                put("hashes", JSONObject().apply {
                    put("prompts", sha256(promptsFile))
                    put("knowledge_db", sha256(dbFile))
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
