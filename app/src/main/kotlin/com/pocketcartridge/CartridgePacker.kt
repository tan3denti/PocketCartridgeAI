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
    data class PackResult(val pcartFile: File, val fileCount: Int, val cartridgeName: String, val chunkCount: Int = fileCount)

    private const val CHUNK_SIZE_CHARS = 500
    private const val CHUNK_OVERLAP_CHARS = 50
    private val CHUNK_BOUNDARIES = charArrayOf('\n', '\t', ' ', '。', '！', '？', '!', '?', '.', '；', ';')

    fun packFromTreeUri(context: Context, treeUri: Uri, customName: String? = null): PackResult {
        val rootDoc = DocumentFile.fromTreeUri(context, treeUri)
            ?: throw IllegalArgumentException("選択されたフォルダにアクセスできません。")
        val folderName = rootDoc.name ?: "custom_cartridge"
        val cartridgeName = customName?.takeIf { it.isNotBlank() } ?: folderName
        val items = mutableListOf<KnowledgeDocument>()
        collectFilesRecursively(context, rootDoc, "", items)
        if (items.isEmpty()) throw IllegalStateException("フォルダ内に読み込めるテキストファイルが見つかりません。")

        val tmpDir = File(context.cacheDir, "tmp_pack_${System.currentTimeMillis()}").apply { mkdirs() }
        try {
            val dbFile = File(tmpDir, "knowledge.db")
            var chunkCount = 0
            SQLiteDatabase.openOrCreateDatabase(dbFile, null).use { db ->
                db.execSQL("CREATE TABLE knowledge (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, content TEXT NOT NULL, source TEXT NOT NULL, license TEXT NOT NULL)")
                db.beginTransaction()
                try {
                    val insert = db.compileStatement("INSERT INTO knowledge (title, content, source, license) VALUES (?, ?, ?, ?)")
                    var inserted = 0
                    for (doc in items) {
                        val records = if (doc.isCsv) csvRows(doc.content) else splitIntoChunks(doc.content).mapIndexed { i, chunk ->
                            val total = splitIntoChunks(doc.content).size
                            chunk to if (total == 1) doc.title else "${doc.title} (${i + 1}/$total)"
                        }.map { (content, title) -> title to content }
                        records.forEach { (title, content) ->
                            insert.clearBindings()
                            insert.bindString(1, title)
                            insert.bindString(2, content)
                            insert.bindString(3, doc.path)
                            insert.bindString(4, "Local User Knowledge")
                            insert.executeInsert()
                            inserted++
                        }
                    }
                    chunkCount = inserted
                    db.setTransactionSuccessful()
                } finally { db.endTransaction() }
            }

            val templateText = """Answer the user's question clearly based on the provided Reference Knowledge.
                |Use only relevant reference information; do not fabricate facts. If no reference is provided, answer normally without claiming to have searched.
                |For comparisons, rankings, or aggregation, analyze all provided records. Respond in the same language as the user's question.
                |
                |User Question:
                |{{user_request}}
                |
                |Reference Knowledge:
                |{{knowledge}}""".trimMargin()
            val promptsFile = File(tmpDir, "prompts.json")
            promptsFile.writeText(JSONObject().put("code_generation", JSONObject().put("template", templateText)).toString(2), Charsets.UTF_8)
            val slug = cartridgeName.replace(Regex("[^a-zA-Z0-9]+"), "-").trim('-').lowercase().ifEmpty { "custom" }
            val manifestFile = File(tmpDir, "manifest.json")
            val manifest = JSONObject().apply {
                put("cartridge_id", "cartridge.$slug.v1")
                put("name", cartridgeName)
                put("version", "1.0.0")
                put("compatible_base_models", JSONArray().put("gemma-4-e2b-it"))
                put("languages", JSONArray().put("ja").put("en"))
                put("frameworks", JSONArray().put("general"))
                put("hashes", JSONObject().put("prompts", sha256(promptsFile)).put("knowledge_db", sha256(dbFile)))
            }
            manifestFile.writeText(manifest.toString(2), Charsets.UTF_8)
            val safeFilename = cartridgeName.replace(Regex("[\\\\/*?:\"<>|]"), "_")
            val outDir = File(context.filesDir, "packed_pcarts").apply { mkdirs() }
            val outPcart = File(outDir, "$safeFilename.pcart")
            ZipOutputStream(FileOutputStream(outPcart)).use { zos ->
                listOf(manifestFile, promptsFile, dbFile).forEach { file ->
                    zos.putNextEntry(ZipEntry(file.name)); file.inputStream().use { it.copyTo(zos) }; zos.closeEntry()
                }
            }
            return PackResult(outPcart, items.size, cartridgeName, chunkCount)
        } finally { tmpDir.deleteRecursively() }
    }

    private data class KnowledgeDocument(val title: String, val path: String, val content: String, val isCsv: Boolean)

    private fun csvRows(csv: String): List<Pair<String, String>> {
        val rows = parseCsv(csv)
        if (rows.isEmpty()) return emptyList()
        val headers = rows.first().mapIndexed { index, value -> value.ifBlank { "column_${index + 1}" } }
        return rows.drop(1).mapIndexedNotNull { index, row ->
            if (row.all(String::isBlank)) return@mapIndexedNotNull null
            val fields = row.mapIndexed { column, value -> "${headers.getOrElse(column) { "column_${column + 1}" }}: $value" }
            "${index + 1}" to fields.joinToString(" | ")
        }
    }

    /** CSV record parser supports quoted commas and escaped quotes; each record is stored separately. */
    private fun parseCsv(text: String): List<List<String>> {
        val rows = mutableListOf<List<String>>()
        var row = mutableListOf<String>()
        val field = StringBuilder()
        var quoted = false
        var i = 0
        while (i < text.length) {
            val c = text[i]
            when {
                c == '"' && quoted && i + 1 < text.length && text[i + 1] == '"' -> { field.append('"'); i++ }
                c == '"' -> quoted = !quoted
                (c == ',' || c == '\n' || c == '\r') && !quoted -> {
                    row.add(field.toString().trim()); field.setLength(0)
                    if (c == '\n' || c == '\r') {
                        if (c == '\r' && i + 1 < text.length && text[i + 1] == '\n') i++
                        rows.add(row); row = mutableListOf()
                    }
                }
                else -> field.append(c)
            }
            i++
        }
        if (field.isNotEmpty() || row.isNotEmpty()) { row.add(field.toString().trim()); rows.add(row) }
        return rows
    }

    private fun splitIntoChunks(content: String): List<String> {
        val text = content.trim()
        if (text.isEmpty()) return emptyList()
        val chunks = mutableListOf<String>()
        var start = 0
        while (start < text.length) {
            val target = minOf(CHUNK_SIZE_CHARS, text.codePointCount(start, text.length))
            var end = text.offsetByCodePoints(start, target)
            if (end < text.length) {
                val minimum = text.offsetByCodePoints(start, minOf(target, CHUNK_SIZE_CHARS * 3 / 4))
                val boundary = text.lastIndexOfAny(CHUNK_BOUNDARIES, end - 1)
                if (boundary >= minimum) end = boundary + 1
            }
            if (end <= start) end = text.offsetByCodePoints(start, 1)
            text.substring(start, end).trim().takeIf(String::isNotEmpty)?.let(chunks::add)
            if (end >= text.length) break
            val overlap = minOf(CHUNK_OVERLAP_CHARS, (text.codePointCount(start, end) - 1).coerceAtLeast(0))
            val next = text.offsetByCodePoints(end, -overlap)
            start = if (next > start) next else end
        }
        return chunks
    }

    private fun collectFilesRecursively(context: Context, dir: DocumentFile, prefix: String, out: MutableList<KnowledgeDocument>) {
        for (child in dir.listFiles().sortedBy { it.name ?: "" }) {
            val name = child.name ?: continue
            if (name.startsWith(".")) continue
            val path = if (prefix.isEmpty()) name else "$prefix/$name"
            if (child.isDirectory) collectFilesRecursively(context, child, path, out)
            else if (child.isFile && child.length() in 1..1_048_576) {
                val text = context.contentResolver.openInputStream(child.uri)?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }?.trim()
                if (!text.isNullOrEmpty() && !text.contains('\u0000')) {
                    val isCsv = name.substringAfterLast('.', "").equals("csv", ignoreCase = true)
                    out.add(KnowledgeDocument(name.substringBeforeLast('.', name), path, text, isCsv))
                }
            }
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input -> val buffer = ByteArray(8192); while (true) { val count = input.read(buffer); if (count < 0) break; digest.update(buffer, 0, count) } }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
}
