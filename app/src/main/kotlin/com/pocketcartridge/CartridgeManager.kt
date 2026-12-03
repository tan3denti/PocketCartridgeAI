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
            tempZip.outputStream().use { it.copyTo(source) }
            extractionRoot = File(cartridgesDirectory, "tmp_${System.currentTimeMillis()}").apply { mkdirs() }
            unzipSafely(tempZip, extractionRoot)
            val manifestFile = File(extractionRoot, "manifest.json")
            val promptsFile = File(extractionRoot, "prompts.json")
            val knowledgeFile = File(extractionRoot, "knowledge.db")
            if (!manifestFile.isFile) return CartridgeResult.Failure("manifest.json がありません")
            if (!promptsFile.isFile) return CartridgeResult.Failure("prompts.json がありません")
            if (!knowledgeFile.isFile) return CartridgeResult.Failure("knowledge.db がありません")
            val manifest = parseManifest(JSONObject(manifestFile.readText()))
            if (expectedId != null && manifest.cartridgeId != expectedId) return CartridgeResult.Failure("カートリッジIDが一致しません: ${manifest.cartridgeId}")
            verifyHash("prompts.json", promptsFile, manifest.promptsHash)?.let { return CartridgeResult.Failure(it) }
            verifyHash("knowledge.db", knowledgeFile, manifest.knowledgeHash)?.let { return CartridgeResult.Failure(it) }
            validateKnowledgeDatabase(knowledgeFile)
            val target = File(cartridgesDirectory, manifest.cartridgeId)
            if (target.exists()) target.deleteRecursively()
            if (!extractionRoot.renameTo(target)) extractionRoot.copyRecursively(target, overwrite = true)
            CartridgeResult.Success(Cartridge(manifest, JSONObject(File(target, "prompts.json").readText()), File(target, "knowledge.db"), target))
        } catch (error: Exception) {
            CartridgeResult.Failure("カートリッジの読み込みに失敗しました: ${error.message ?: error.javaClass.simpleName}", error)
        } finally { tempZip.delete(); extractionRoot?.takeIf { it.exists() }?.deleteRecursively() }
    }

    fun loadInstalled(cartridgeId: String): CartridgeResult {
        val dir = File(cartridgesDirectory, cartridgeId)
        if (!dir.isDirectory) return CartridgeResult.Failure("インストール済みカートリッジが見つかりません")
        return try {
            val manifestFile = File(dir, "manifest.json")
            val promptsFile = File(dir, "prompts.json")
            val knowledgeFile = File(dir, "knowledge.db")
            val manifest = parseManifest(JSONObject(manifestFile.readText()))
            verifyHash("prompts.json", promptsFile, manifest.promptsHash)?.let { return CartridgeResult.Failure(it) }
            verifyHash("knowledge.db", knowledgeFile, manifest.knowledgeHash)?.let { return CartridgeResult.Failure(it) }
            validateKnowledgeDatabase(knowledgeFile)
            CartridgeResult.Success(Cartridge(manifest, JSONObject(promptsFile.readText()), knowledgeFile, dir))
        } catch (error: Exception) { CartridgeResult.Failure("カートリッジの読み込みに失敗しました: ${error.message ?: error.javaClass.simpleName}", error) }
    }

    fun searchKnowledge(cartridge: Cartridge, query: String, limit: Int = 8): List<KnowledgeEntry> {
        val terms = makeSearchTerms(query)
        if (terms.isEmpty() || limit <= 0) return emptyList()
        val database = openReadOnly(cartridge)
        return try {
            val where = terms.joinToString(" OR ") { "(title LIKE ? ESCAPE '!' OR content LIKE ? ESCAPE '!')" }
            val sql = "SELECT id, title, content, source, license FROM knowledge WHERE $where ORDER BY CASE WHEN title LIKE ? ESCAPE '!' THEN 0 ELSE 1 END, id DESC LIMIT ?"
            val args = mutableListOf<String>()
            terms.forEach { val pattern = likePattern(it); args.add(pattern); args.add(pattern) }
            args.add(likePattern(terms.first())); args.add(limit.toString())
            database.rawQuery(sql, args.toTypedArray()).use { it.toKnowledgeEntries() }
        } finally { database.close() }
    }

    /** Returns all indexed records (bounded to avoid unbounded prompts on device). */
    fun allKnowledge(cartridge: Cartridge, limit: Int = 300): List<KnowledgeEntry> {
        if (limit <= 0) return emptyList()
        val database = openReadOnly(cartridge)
        return try {
            database.rawQuery("SELECT id, title, content, source, license FROM knowledge ORDER BY id ASC LIMIT ?", arrayOf(limit.toString())).use { it.toKnowledgeEntries() }
        } finally { database.close() }
    }

    /** Small metadata summary for the on-device AI's routing decision; no document bodies are loaded. */
    fun knowledgeOverview(cartridge: Cartridge): String {
        val database = openReadOnly(cartridge)
        return try {
            database.rawQuery("SELECT source, COUNT(*) AS records FROM knowledge GROUP BY source ORDER BY source", null).use { cursor ->
                buildList { while (cursor.moveToNext()) add("${cursor.getString(0)} (${cursor.getInt(1)} records)") }.joinToString(", ").take(2_000)
            }
        } finally { database.close() }
    }

    fun buildPrompt(cartridge: Cartridge, userRequest: String, knowledgeEntries: List<KnowledgeEntry>): String {
        val template = cartridge.prompts.optJSONObject("code_generation")?.optString("template")
            ?: "リクエストに回答してください。\n\nリクエスト:\n{{user_request}}\n\n参考情報:\n{{knowledge}}"
        val knowledge = if (knowledgeEntries.isEmpty()) "（関連するローカル知識はありません）" else knowledgeEntries.joinToString("\n\n") {
            "【${it.title}】\n${it.content}\n出典: ${it.source}"
        }
        return template.replace("{{user_request}}", userRequest).replace("{{knowledge}}", knowledge)
    }

    fun delete(cartridgeId: String): Boolean { val dir = File(cartridgesDirectory, cartridgeId); return !dir.exists() || dir.deleteRecursively() }
    fun installedIds(): List<String> = cartridgesDirectory.listFiles()?.filter { it.isDirectory && !it.name.startsWith("tmp_") }?.map { it.name } ?: emptyList()

    private fun openReadOnly(cartridge: Cartridge) = SQLiteDatabase.openDatabase(cartridge.databaseFile.absolutePath, null, SQLiteDatabase.OPEN_READONLY)
    private fun validateKnowledgeDatabase(file: File) { SQLiteDatabase.openDatabase(file.absolutePath, null, SQLiteDatabase.OPEN_READONLY).use { it.rawQuery("SELECT id, title, content, source, license FROM knowledge LIMIT 0", null).use { } } }
    private fun makeSearchTerms(query: String): List<String> {
        val terms = linkedSetOf<String>()
        for (token in query.trim().split(Regex("\\s+")).filter(String::isNotBlank)) {
            val isCjk = token.any { it in '\u3040'..'\u30ff' || it in '\u3400'..'\u9fff' }
            if (isCjk && token.length > 2) for (index in 0 until token.length - 1) { terms.add(token.substring(index, index + 2)); if (terms.size >= 12) return terms.toList() }
            else { terms.add(token); if (terms.size >= 12) return terms.toList() }
        }
        return terms.toList()
    }
    private fun likePattern(term: String) = "%" + term.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"
    private fun parseManifest(json: JSONObject) = CartridgeManifest(
        json.getString("cartridge_id"), json.optString("name", json.getString("cartridge_id")), json.optString("version", "1.0"),
        json.optJSONArray("compatible_base_models")?.toStringList() ?: emptyList(), json.optJSONArray("languages")?.toStringList() ?: emptyList(),
        json.optJSONArray("frameworks")?.toStringList() ?: emptyList(), json.optJSONObject("hashes")?.optString("prompts"), json.optJSONObject("hashes")?.optString("knowledge_db")
    )
    private fun verifyHash(name: String, file: File, expected: String?): String? {
        if (expected.isNullOrBlank()) return null
        return if (sha256(file).equals(expected, true)) null else "$name のSHA-256が一致しません"
    }
    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input -> val buffer = ByteArray(8192); while (true) { val count = input.read(buffer); if (count < 0) break; digest.update(buffer, 0, count) } }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
    private fun unzipSafely(zip: File, destination: File) {
        val prefix = destination.canonicalFile.absolutePath + File.separator
        ZipInputStream(zip.inputStream().buffered()).use { input ->
            while (true) {
                val entry = input.nextEntry ?: break
                val output = File(destination, entry.name)
                if (!output.canonicalFile.absolutePath.startsWith(prefix)) throw SecurityException("不正なZIPパスです: ${entry.name}")
                if (entry.isDirectory) output.mkdirs() else { output.parentFile?.mkdirs(); output.outputStream().use { input.copyTo(it) } }
                input.closeEntry()
            }
        }
    }
}

data class CartridgeManifest(val cartridgeId: String, val name: String, val version: String, val compatibleBaseModels: List<String>, val languages: List<String>, val frameworks: List<String>, val promptsHash: String?, val knowledgeHash: String?)
data class Cartridge(val manifest: CartridgeManifest, val prompts: JSONObject, val databaseFile: File, val directory: File)
data class KnowledgeEntry(val id: String, val title: String, val content: String, val source: String, val license: String)
sealed class CartridgeResult { data class Success(val cartridge: Cartridge) : CartridgeResult(); data class Failure(val message: String, val cause: Throwable? = null) : CartridgeResult() }
private fun JSONArray.toStringList(): List<String> = (0 until length()).map { getString(it) }
private fun android.database.Cursor.toKnowledgeEntries(): List<KnowledgeEntry> = buildList {
    val id = getColumnIndexOrThrow("id"); val title = getColumnIndexOrThrow("title"); val content = getColumnIndexOrThrow("content"); val source = getColumnIndexOrThrow("source"); val license = getColumnIndexOrThrow("license")
    while (moveToNext()) add(KnowledgeEntry(getString(id), getString(title), getString(content), getString(source), getString(license)))
}
