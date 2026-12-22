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
        val cartridgeName: String,
        val chunkCount: Int = fileCount
    )

    private data class KnowledgeDocument(
        val title: String,
        val path: String,
        val content: String,
        val isCsv: Boolean,
    )

    private const val CHUNK_SIZE_CHARS = 500
    private const val CHUNK_OVERLAP_CHARS = 50
    private val CHUNK_BOUNDARIES = charArrayOf('\n', '\t', ' ', '。', '！', '？', '!', '?', '.', '；', ';')

    fun packFromTreeUri(
        context: Context,
        treeUri: Uri,
        customName: String? = null
    ): PackResult {
        val rootDoc = DocumentFile.fromTreeUri(context, treeUri)
            ?: throw IllegalArgumentException("選択されたフォルダにアクセスできません。")

        val folderName = rootDoc.name ?: "custom_cartridge"
        val cartridgeName = customName?.takeIf { it.isNotBlank() } ?: folderName

        val items = mutableListOf<KnowledgeDocument>()
        collectFilesRecursively(context, rootDoc, "", items)

        if (items.isEmpty()) {
            throw IllegalStateException("フォルダ内に読み込めるテキストファイルが見つかりません。")
        }

        val tmpDir = File(context.cacheDir, "tmp_pack_${System.currentTimeMillis()}").apply { mkdirs() }

        try {
            val dbFile = File(tmpDir, "knowledge.db")
            var chunkCount = 0
            val db = SQLiteDatabase.openOrCreateDatabase(dbFile, null)
            try {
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

                db.beginTransaction()
                try {
                    val insertKnowledge = db.compileStatement(
                        "INSERT INTO knowledge (title, content, source, license) VALUES (?, ?, ?, ?);"
                    )
                    var insertedChunkCount = 0
                    for (document in items) {
                        val records: List<Pair<String, String>> = if (document.isCsv) {
                            splitCsvIntoRows(document.content).mapIndexed { index, row ->
                                val title = "${document.title} - row ${index + 1}"
                                title to row
                            }
                        } else {
                            val chunks = splitIntoChunks(document.content)
                            chunks.mapIndexed { index, chunk ->
                                // 複数チャンクの場合も、元ファイル名で検索できるようタイトルに通し番号を付ける。
                                val title = if (chunks.size == 1) {
                                    document.title
                                } else {
                                    "${document.title}（${index + 1} 番目、全 ${chunks.size} チャンク）"
                                }
                                title to chunk
                            }
                        }

                        for ((title, content) in records) {
                            insertKnowledge.clearBindings()
                            insertKnowledge.bindString(1, title)
                            insertKnowledge.bindString(2, content)
                            insertKnowledge.bindString(3, document.path)
                            insertKnowledge.bindString(4, "Local User Knowledge")
                            insertKnowledge.executeInsert()
                            insertedChunkCount++
                        }
                    }
                    chunkCount = insertedChunkCount
                    db.setTransactionSuccessful()
                } finally {
                    db.endTransaction()
                }
            } finally {
                db.close()
            }

            val templateText = """
                Answer the user's question clearly based on the provided Reference Knowledge.
- If the user asks for comparison, ranking, or aggregation (e.g., fastest, cheapest, fewest ingredients), analyze the numbers and lists in the Reference Knowledge and propose the best matching option(s) with clear reasons.
- Do not fabricate facts outside the Reference Knowledge. Only if the Reference Knowledge contains no relevant information at all, state that you do not know.
- Respond in the same language as the user's question.

                User Question:
                {{user_request}}

                Reference Knowledge:
                {{knowledge}}

            """.trimIndent()

            val promptsFile = File(tmpDir, "prompts.json")
            val promptsJson = JSONObject().apply {
                put("code_generation", JSONObject().apply {
                    put("template", templateText)
                })
            }
            promptsFile.writeText(promptsJson.toString(2), Charsets.UTF_8)

            val baseSlug = cartridgeName.replace(Regex("[^a-zA-Z0-9]+"), "-")
                .trim('-')
                .lowercase()
                .ifEmpty { "custom" }
            // 日本語名など非ASCIIを含む名前はslugが衝突する（料理もペットも
            // customになる）ため、名前のハッシュを混ぜてIDを一意にする。
            val slug = if (cartridgeName.any { it.code > 127 }) {
                val digest = MessageDigest.getInstance("SHA-256")
                    .digest(cartridgeName.toByteArray(Charsets.UTF_8))
                val hash = digest.take(4).joinToString("") { "%02x".format(it) }
                "$baseSlug-$hash"
            } else baseSlug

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
                cartridgeName = cartridgeName,
                chunkCount = chunkCount
            )
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    private fun splitCsvIntoRows(csv: String): List<String> {
        val parsedRows = parseCsv(csv)
        if (parsedRows.isEmpty()) return emptyList()

        val headers = parsedRows.first().mapIndexed { index, header ->
            header.ifBlank { "column_${index + 1}" }
        }

        return parsedRows.drop(1).mapIndexed { index, row ->
            val fields = row.mapIndexed { columnIndex, value ->
                val header = headers.getOrElse(columnIndex) {
                    "column_${columnIndex + 1}"
                }

                "$header: $value"
            }

            "row ${index + 1}\n" + fields.joinToString("\n")
        }
    }

    private fun parseCsv(text: String): List<List<String>> {
        val rows = mutableListOf<List<String>>()
        var row = mutableListOf<String>()
        var field = StringBuilder()
        var quoted = false
        var index = 0

        while (index < text.length) {
            val char = text[index]

            when {
                char == '"' && quoted &&
                    index + 1 < text.length &&
                    text[index + 1] == '"' -> {
                    field.append('"')
                    index++
                }

                char == '"' -> {
                    quoted = !quoted
                }

                (char == ',' || char == '\n' || char == '\r') && !quoted -> {
                    row.add(field.toString().trim())
                    field = StringBuilder()

                    if (char == '\n' || char == '\r') {
                        if (
                            char == '\r' &&
                            index + 1 < text.length &&
                            text[index + 1] == '\n'
                        ) {
                            index++
                        }

                        rows.add(row)
                        row = mutableListOf()
                    }
                }

                else -> field.append(char)
            }

            index++
        }

        if (field.isNotEmpty() || row.isNotEmpty()) {
            row.add(field.toString().trim())
            rows.add(row)
        }

        return rows
    }

    /**
     * Splits text into approximately 500 Unicode code points with a 50-code-point overlap.
     * When possible, a chunk ends at a nearby sentence or whitespace boundary.
     */
    private fun splitIntoChunks(content: String): List<String> {
        val text = content.trim()
        if (text.isEmpty()) return emptyList()

        val chunks = mutableListOf<String>()
        var start = 0
        while (start < text.length) {
            val remainingCodePoints = text.codePointCount(start, text.length)
            val targetCodePoints = minOf(CHUNK_SIZE_CHARS, remainingCodePoints)
            var end = text.offsetByCodePoints(start, targetCodePoints)

            if (end < text.length) {
                val minimumBoundary = text.offsetByCodePoints(
                    start,
                    minOf(targetCodePoints, CHUNK_SIZE_CHARS * 3 / 4)
                )
                val boundaryIndex = text.lastIndexOfAny(CHUNK_BOUNDARIES, end - 1)
                if (boundaryIndex >= minimumBoundary) {
                    end = boundaryIndex + 1
                }
            }

            if (end <= start) {
                end = text.offsetByCodePoints(start, 1)
            }

            val chunk = text.substring(start, end).trim()
            if (chunk.isNotEmpty()) chunks.add(chunk)
            if (end >= text.length) break

            val chunkCodePoints = text.codePointCount(start, end)
            val overlap = minOf(CHUNK_OVERLAP_CHARS, (chunkCodePoints - 1).coerceAtLeast(0))
            val nextStart = text.offsetByCodePoints(end, -overlap)
            start = if (nextStart > start) nextStart else end
        }
        return chunks
    }

    private fun collectFilesRecursively(
        context: Context,
        dir: DocumentFile,
        prefix: String,
        out: MutableList<KnowledgeDocument>,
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
                    val text = context.contentResolver
                        .openInputStream(child.uri)
                        ?.bufferedReader(Charsets.UTF_8)
                        ?.use { it.readText() }
                        ?.trim()
                    if (!text.isNullOrEmpty() && !text.contains('\u0000')) {
                        val title = name.substringBeforeLast('.', name)
                        val isCsv = name.substringAfterLast('.', "")
                            .equals("csv", ignoreCase = true)
                        out.add(
                            KnowledgeDocument(
                                title = title,
                                path = relPath,
                                content = text,
                                isCsv = isCsv,
                            ),
                        )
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
