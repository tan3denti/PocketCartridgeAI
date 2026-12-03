package com.pocketcartridge

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream

class CartridgeManager(private val context: Context) {
    private val cartridgesDirectory = File(context.filesDir, "cartridges").apply { mkdirs() }

    fun install(source: InputStream, expectedId: String? = null): CartridgeResult {
        val tempZip = File.createTempFile("cartridge_", ".pcart", context.cacheDir)
        var extractionRoot: File? = null
        return try {
            tempZip.outputStream().use { output -> source.copyTo(output) }
            extractionRoot = File(cartridgesDirectory, "tmp_${System.currentTimeMillis()}").apply { mkdirs() }
            unzipSafely(tempZip, extractionRoot)

            val manifestFile = File(extractionRoot, "manifest.json")
            val promptsFile = File(extractionRoot, "prompts.json")
            val knowledgeFile = File(extractionRoot, "knowledge.db")

            if (!manifestFile.isFile) return CartridgeResult.Failure("manifest.json がありません")
            if (!promptsFile.isFile) return CartridgeResult.Failure("prompts.json がありません")
            if (!knowledgeFile.isFile) return CartridgeResult.Failure("knowledge.db がありません")

            val manifest = parseManifest(JSONObject(manifestFile.readText()))
            if (expectedId != null && manifest.cartridgeId != expectedId) {
                return CartridgeResult.Failure("カートリッジIDが一致しません: ${manifest.cartridgeId}")
            }

            verifyHash("prompts.json", promptsFile, manifest.promptsHash)?.let {
                return CartridgeResult.Failure(it)
            }
            verifyHash("knowledge.db", knowledgeFile, manifest.knowledgeHash)?.let {
                return CartridgeResult.Failure(it)
            }

            validateKnowledgeDatabase(knowledgeFile)

            val target = File(cartridgesDirectory, manifest.cartridgeId)
            if (target.exists()) target.deleteRecursively()
            if (!extractionRoot.renameTo(target)) extractionRoot.copyRecursively(target, overwrite = true)

            CartridgeResult.Success(
                Cartridge(
                    manifest,
                    JSONObject(File(target, "prompts.json").readText()),
                    File(target, "knowledge.db"),
                    target,
                ),
            )
        } catch (error: Exception) {
            CartridgeResult.Failure("カートリッジの読み込みに失敗しました: ${error.message ?: error.javaClass.simpleName}", error)
        } finally {
            tempZip.delete()
            extractionRoot?.takeIf { it.exists() }?.deleteRecursively()
        }
    }

    fun loadInstalled(cartridgeId: String): CartridgeResult {
        val dir = File(cartridgesDirectory, cartridgeId)
        if (!dir.isDirectory) return CartridgeResult.Failure("インストール済みカートリッジが見つかりません")

        return try {
            val manifestFile = File(dir, "manifest.json")
            val promptsFile = File(dir, "prompts.json")
            val knowledgeFile = File(dir, "knowledge.db")
            val manifest = parseManifest(JSONObject(manifestFile.readText()))

            verifyHash("prompts.json", promptsFile, manifest.promptsHash)?.let {
                return CartridgeResult.Failure(it)
            }
            verifyHash("knowledge.db", knowledgeFile, manifest.knowledgeHash)?.let {
                return CartridgeResult.Failure(it)
            }
            validateKnowledgeDatabase(knowledgeFile)

            CartridgeResult.Success(
                Cartridge(manifest, JSONObject(promptsFile.readText()), knowledgeFile, dir),
            )
        } catch (error: Exception) {
            CartridgeResult.Failure("カートリッジの読み込みに失敗しました: ${error.message ?: error.javaClass.simpleName}", error)
        }
    }

    // FTS5に依存せず、全Android標準SQLiteで動くLIKE検索。
    fun searchKnowledge(cartridge: Cartridge, query: String, limit: Int = 8): List<KnowledgeEntry> {
        val terms = makeSearchTerms(query)
        if (terms.isEmpty() || limit <= 0) return emptyList()

        val database = SQLiteDatabase.openDatabase(
            cartridge.databaseFile.absolutePath,
            null,
            SQLiteDatabase.OPEN_READONLY,
        )

        return try {
            val where = terms.joinToString(" OR ") { "(title LIKE ? ESCAPE '!' OR content LIKE ? ESCAPE '!')" }
            val sql = """
                SELECT id, title, content, source, license
                FROM knowledge
                WHERE $where
                ORDER BY CASE WHEN title LIKE ? ESCAPE '!' THEN 0 ELSE 1 END, id DESC
                LIMIT ?
            """.trimIndent()

            val args = mutableListOf<String>()
            terms.forEach { term ->
                val pattern = likePattern(term)
                args.add(pattern)
                args.add(pattern)
            }
            args.add(likePattern(terms.first()))
            args.add(limit.toString())

            database.rawQuery(sql, args.toTypedArray()).use { cursor ->
                buildKnowledgeEntries(cursor)
            }
        } finally {
            database.close()
        }
    }

    fun knowledgeOverview(cartridge: Cartridge): String {
        val database = SQLiteDatabase.openDatabase(
            cartridge.databaseFile.absolutePath,
            null,
            SQLiteDatabase.OPEN_READONLY,
        )

        return try {
            database.rawQuery(
                """
                SELECT source, COUNT(*) AS record_count
                FROM knowledge
                GROUP BY source
                ORDER BY source
                """.trimIndent(),
                null,
            ).use { cursor ->
                buildList {
                    while (cursor.moveToNext()) {
                        val source = cursor.getString(0)
                        val count = cursor.getInt(1)
                        add("$source ($count records)")
                    }
                }.joinToString(", ").take(2_000)
            }
        } finally {
            database.close()
        }
    }

    fun getAllKnowledge(
        cartridge: Cartridge,
        limit: Int = 300,
    ): List<KnowledgeEntry> {
        if (limit <= 0) return emptyList()

        val database = SQLiteDatabase.openDatabase(
            cartridge.databaseFile.absolutePath,
            null,
            SQLiteDatabase.OPEN_READONLY,
        )

        return try {
            database.rawQuery(
                """
                SELECT id, title, content, source, license
                FROM knowledge
                ORDER BY id ASC
                LIMIT ?
                """.trimIndent(),
                arrayOf(limit.toString()),
            ).use { cursor ->
                buildKnowledgeEntries(cursor)
            }
        } finally {
            database.close()
        }
    }

    private fun buildKnowledgeEntries(cursor: android.database.Cursor): List<KnowledgeEntry> =
        buildList {
            val idIndex = cursor.getColumnIndexOrThrow("id")
            val titleIndex = cursor.getColumnIndexOrThrow("title")
            val contentIndex = cursor.getColumnIndexOrThrow("content")
            val sourceIndex = cursor.getColumnIndexOrThrow("source")
            val licenseIndex = cursor.getColumnIndexOrThrow("license")

            while (cursor.moveToNext()) {
                add(
                    KnowledgeEntry(
                        id = cursor.getString(idIndex),
                        title = cursor.getString(titleIndex),
                        content = cursor.getString(contentIndex),
                        source = cursor.getString(sourceIndex),
                        license = cursor.getString(licenseIndex),
                    ),
                )
            }
        }

    fun buildPrompt(cartridge: Cartridge, userRequest: String, knowledgeEntries: List<KnowledgeEntry>): String {
        val template = cartridge.prompts
            .optJSONObject("code_generation")
            ?.optString("template")
            ?: "要約に基づいてAndroid向けのコードを生成してください。\n\nリクエスト:\n{{user_request}}\n\n参考情報:\n{{knowledge}}"

        val knowledge = if (knowledgeEntries.isEmpty()) {
            "（関連するローカル知識はありません）"
        } else {
            knowledgeEntries.joinToString("\n\n") {
                "【${it.title}】\n${it.content}\n出典: ${it.source}"
            }
        }

        return template
            .replace("{{user_request}}", userRequest)
            .replace("{{knowledge}}", knowledge)
    }

    fun delete(cartridgeId: String): Boolean {
        val dir = File(cartridgesDirectory, cartridgeId)
        return !dir.exists() || dir.deleteRecursively()
    }

    fun installedIds(): List<String> =
        cartridgesDirectory.listFiles()?.filter { it.isDirectory && !it.name.startsWith("tmp_") }?.map { it.name } ?: emptyList()

    private fun validateKnowledgeDatabase(file: File) {
        val database = SQLiteDatabase.openDatabase(file.absolutePath, null, SQLiteDatabase.OPEN_READONLY)
        try {
            database.rawQuery("SELECT id, title, content, source, license FROM knowledge LIMIT 0", null).use { }
        } finally {
            database.close()
        }
    }

    private fun makeSearchTerms(query: String): List<String> {
        val normalized = query.trim()
        if (normalized.isEmpty()) return emptyList()

        val terms = linkedSetOf<String>()
        val tokens = normalized.split(Regex("\\s+")).filter { it.isNotBlank() }
        for (token in tokens) {
            val isCjk = token.any { char ->
                char in '\u3040'..'\u30ff' || char in '\u3400'..'\u9fff'
            }
            if (isCjk && token.length > 2) {
                for (index in 0 until token.length - 1) {
                    terms.add(token.substring(index, index + 2))
                    if (terms.size >= 12) return terms.toList()
                }
            } else {
                terms.add(token)
                if (terms.size >= 12) return terms.toList()
            }
        }
        return terms.toList()
    }

    private fun likePattern(term: String): String =
        "%" + term.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"

    private fun parseManifest(json: JSONObject): CartridgeManifest {
        return CartridgeManifest(
            cartridgeId = json.getString("cartridge_id"),
            name = json.optString("name", json.getString("cartridge_id")),
            version = json.optString("version", "1.0"),
            compatibleBaseModels = json.optJSONArray("compatible_base_models")?.toStringList() ?: emptyList(),
            languages = json.optJSONArray("languages")?.toStringList() ?: emptyList(),
            frameworks = json.optJSONArray("frameworks")?.toStringList() ?: emptyList(),
            promptsHash = json.optJSONObject("hashes")?.optString("prompts"),
            knowledgeHash = json.optJSONObject("hashes")?.optString("knowledge_db"),
        )
    }

    private fun verifyHash(fileName: String, file: File, expectedHash: String?): String? {
        if (expectedHash.isNullOrBlank()) return null
        val actual = sha256(file)
        return if (actual.equals(expectedHash, ignoreCase = true)) null else "$fileName のSHA-256が一致しません"
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(8192)
            while (true) {
                val count = input.read(buffer)
                if (count == -1) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun unzipSafely(zip: File, destination: File) {
        val destinationCanonical = destination.canonicalFile
        val destinationPrefix = destinationCanonical.absolutePath + File.separator

        ZipInputStream(zip.inputStream().buffered()).use { input ->
            var entry: ZipEntry?
            while (input.nextEntry.also { entry = it } != null) {
                val zipEntry = entry ?: continue
                val output = File(destination, zipEntry.name)
                val outputCanonical = output.canonicalFile

                if (!outputCanonical.absolutePath.startsWith(destinationPrefix)) {
                    throw SecurityException("不正なZIPパスです: ${zipEntry.name}")
                }

                if (zipEntry.isDirectory) {
                    output.mkdirs()
                    input.closeEntry()
                    continue
                }

                output.parentFile?.mkdirs()
                output.outputStream().use { outputStream -> input.copyTo(outputStream) }
                input.closeEntry()
            }
        }
    }
}

data class CartridgeManifest(
    val cartridgeId: String,
    val name: String,
    val version: String,
    val compatibleBaseModels: List<String>,
    val languages: List<String>,
    val frameworks: List<String>,
    val promptsHash: String?,
    val knowledgeHash: String?,
)

data class Cartridge(
    val manifest: CartridgeManifest,
    val prompts: JSONObject,
    val databaseFile: File,
    val directory: File,
)

data class KnowledgeEntry(
    val id: String,
    val title: String,
    val content: String,
    val source: String,
    val license: String,
)

sealed class CartridgeResult {
    data class Success(val cartridge: Cartridge) : CartridgeResult()
    data class Failure(val message: String, val cause: Throwable? = null) : CartridgeResult()
}

private fun JSONArray.toStringList(): List<String> =
    (0 until length()).map { getString(it) }
```[cite: 6]
