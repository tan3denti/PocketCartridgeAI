package com.pocketcartridge

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream

class CartridgeManager(private val context: Context) {
    private val cartridgesDirectory = File(context.filesDir, "cartridges").apply { mkdirs() }

    // 内蔵テンプレートを編集ダイアログ（MainActivity）から参照するため公開する。
    companion object {
        // 悪意ある.pcart（ZIP爆弾・巨大ファイル）から端末を守るための上限。
        const val MAX_PCART_BYTES = 512L * 1024 * 1024
        const val MAX_EXTRACTED_BYTES = 512L * 1024 * 1024
        const val MAX_ZIP_ENTRIES = 10_000
        const val MAX_JSON_BYTES = 16L * 1024 * 1024

        // cartridge_idはフォルダー名になるため、安全な文字だけに制限する。
        val CARTRIDGE_ID_REGEX = Regex("^[A-Za-z0-9][A-Za-z0-9._-]*$")

        // template編集前の原本を退避するファイル名（.pcart再パック時には含めない）。
        const val ORIGINAL_PROMPTS_NAME = "prompts.json.orig"

        // 内蔵テンプレート（通常用）。templateが無いときの既定文も兼ねる。
        // 内蔵テンプレート（通常用）。templateが無いときの既定文も兼ねる。
        const val DEFAULT_TEMPLATE =
            "Answer based on the reference information below.\n\nRequest:\n{{user_request}}\n\nReference information:\n{{knowledge}}"

        // 内蔵テンプレート（ロールプレイ用）。
        // カートリッジにキャラクター設定や世界観を入れておくと、
        // {{knowledge}}として渡された中身を読んでなりきって答える。
        const val ROLEPLAY_TEMPLATE =
            "Read the cartridge contents below and roleplay as what is inside.\n" +
                "If it describes a character or world, stay consistent with that personality, tone, and knowledge. " +
                "For things not in the settings, answer naturally while staying in character. " +
                "If there is no content, do not invent settings; just answer naturally. " +
                "Speak as the character, without explanations or notes.\n\n" +
                "Cartridge contents:\n{{knowledge}}\n\n" +
                "Message:\n{{user_request}}"
    }

    /** cartridge_idとして安全か（パス区切りや".."による脱出を防ぐ）。 */
    private fun isValidCartridgeId(cartridgeId: String): Boolean =
        cartridgeId.length in 1..128 &&
            !cartridgeId.contains("..") &&
            CARTRIDGE_ID_REGEX.matches(cartridgeId)

    /**
     * cartridge_idから保存フォルダーを解決する。
     * 正規化後の親がcartridgesDirectoryでなければnullを返す。
     */
    private fun resolveCartridgeDir(cartridgeId: String): File? {
        if (!isValidCartridgeId(cartridgeId)) return null
        val dir = File(cartridgesDirectory, cartridgeId)
        return if (dir.canonicalFile.parentFile == cartridgesDirectory.canonicalFile) dir else null
    }

    /** 上限を超えたら例外を投げながらコピーする（巨大ファイルの取り込み防止）。 */
    private fun copyWithLimit(source: InputStream, output: OutputStream, maxBytes: Long): Long {
        val buffer = ByteArray(8192)
        var total = 0L
        while (true) {
            val count = source.read(buffer)
            if (count == -1) break
            total += count
            if (total > maxBytes) {
                throw SecurityException("ファイルサイズが上限（${maxBytes / (1024 * 1024)}MB）を超えています")
            }
            output.write(buffer, 0, count)
        }
        return total
    }

    /** サイズ上限を確認してからJSON等のテキストを読む（巨大readText防止）。 */
    private fun readTextLimited(file: File, maxBytes: Long = MAX_JSON_BYTES): String {
        if (file.length() > maxBytes) {
            throw SecurityException("${file.name} が大きすぎます（上限${maxBytes / (1024 * 1024)}MB）")
        }
        return file.readText()
    }

    fun install(source: InputStream, expectedId: String? = null): CartridgeResult {
        val tempZip = File.createTempFile("cartridge_", ".pcart", context.cacheDir)
        var extractionRoot: File? = null
        return try {
            // 取り込みコピーにも上限を設ける。
            tempZip.outputStream().use { output -> copyWithLimit(source, output, MAX_PCART_BYTES) }
            extractionRoot = File(cartridgesDirectory, "tmp_${System.currentTimeMillis()}").apply { mkdirs() }
            unzipSafely(tempZip, extractionRoot)

            val manifestFile = File(extractionRoot, "manifest.json")
            val promptsFile = File(extractionRoot, "prompts.json")
            val knowledgeFile = File(extractionRoot, "knowledge.db")

            if (!manifestFile.isFile) return CartridgeResult.Failure("manifest.json がありません")
            if (!promptsFile.isFile) return CartridgeResult.Failure("prompts.json がありません")
            if (!knowledgeFile.isFile) return CartridgeResult.Failure("knowledge.db がありません")

            val manifest = parseManifest(JSONObject(readTextLimited(manifestFile)))
            // manifest内のIDがフォルダー名として安全か必ず検証する。
            if (!isValidCartridgeId(manifest.cartridgeId)) {
                return CartridgeResult.Failure("不正なカートリッジIDです: ${manifest.cartridgeId}")
            }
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

            val target = resolveCartridgeDir(manifest.cartridgeId)
                ?: return CartridgeResult.Failure("不正なカートリッジIDです: ${manifest.cartridgeId}")
            // 既存を消してからコピーすると途中失敗で両方失うため、
            // 展開完了後にrenameでスワップし、失敗時は旧を戻す。
            val backup = File(cartridgesDirectory, "tmp_old_${System.currentTimeMillis()}")
            val hadTarget = target.exists()
            if (hadTarget && !target.renameTo(backup)) {
                return CartridgeResult.Failure("既存カートリッジの退避に失敗しました")
            }
            val root = extractionRoot ?: return CartridgeResult.Failure("展開先がありません")
            val moved = root.renameTo(target) || run {
                root.copyRecursively(target, overwrite = true)
                File(target, "manifest.json").isFile &&
                    File(target, "prompts.json").isFile &&
                    File(target, "knowledge.db").isFile
            }
            if (!moved) {
                target.deleteRecursively()
                if (hadTarget) backup.renameTo(target)
                return CartridgeResult.Failure("カートリッジの配置に失敗しました")
            }
            if (hadTarget) backup.deleteRecursively()

            CartridgeResult.Success(
                Cartridge(
                    manifest,
                    JSONObject(readTextLimited(File(target, "prompts.json"))),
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
        // ID検証を通らないパスは読まない。
        val dir = resolveCartridgeDir(cartridgeId)
            ?: return CartridgeResult.Failure("不正なカートリッジIDです: $cartridgeId")
        if (!dir.isDirectory) return CartridgeResult.Failure("インストール済みカートリッジが見つかりません")

        return try {
            val manifestFile = File(dir, "manifest.json")
            val promptsFile = File(dir, "prompts.json")
            val knowledgeFile = File(dir, "knowledge.db")
            val manifest = parseManifest(JSONObject(readTextLimited(manifestFile)))
            if (manifest.cartridgeId != cartridgeId) {
                return CartridgeResult.Failure("カートリッジIDが一致しません: ${manifest.cartridgeId}")
            }

            verifyHash("prompts.json", promptsFile, manifest.promptsHash)?.let {
                return CartridgeResult.Failure(it)
            }
            verifyHash("knowledge.db", knowledgeFile, manifest.knowledgeHash)?.let {
                return CartridgeResult.Failure(it)
            }
            validateKnowledgeDatabase(knowledgeFile)

            CartridgeResult.Success(
                Cartridge(manifest, JSONObject(readTextLimited(promptsFile)), knowledgeFile, dir),
            )
        } catch (error: Exception) {
            CartridgeResult.Failure("カートリッジの読み込みに失敗しました: ${error.message ?: error.javaClass.simpleName}", error)
        }
    }

    // FTS5に依存せず、全Android標準SQLiteで動くLIKE検索。
    // 候補を多めに取得し、Kotlin側でマッチ数とタイトル一致により順位付けする。
    fun searchKnowledge(cartridge: Cartridge, query: String, limit: Int = 8): List<KnowledgeEntry> {
        val terms = makeSearchTerms(query)
        if (terms.isEmpty() || limit <= 0) return emptyList()

        val database = SQLiteDatabase.openDatabase(
            cartridge.databaseFile.absolutePath,
            null,
            SQLiteDatabase.OPEN_READONLY,
        )

        val candidates = try {
            val where = terms.joinToString(" OR ") { "(title LIKE ? ESCAPE '!' OR content LIKE ? ESCAPE '!')" }
            val sql = """
                SELECT id, title, content, source, license
                FROM knowledge
                WHERE $where
                ORDER BY id DESC
                LIMIT ?
            """.trimIndent()

            val args = mutableListOf<String>()
            terms.forEach { term ->
                val pattern = likePattern(term)
                args.add(pattern)
                args.add(pattern)
            }
            // スコアリングで絞るため、候補は必要数の8倍（最大200件）まで取る。
            args.add(minOf(limit * 8, 200).toString())

            database.rawQuery(sql, args.toTypedArray()).use { cursor ->
                buildKnowledgeEntries(cursor)
            }
        } finally {
            database.close()
        }

        // 検索語のマッチ数（タイトル一致は重く）でスコアリングする。
        val scored = candidates.map { entry ->
            var score = 0
            var matchedTerms = 0
            var titleMatched = false
            for (term in terms) {
                val inTitle = entry.title.contains(term, ignoreCase = true)
                val inContent = entry.content.contains(term, ignoreCase = true)
                if (inTitle || inContent) matchedTerms++
                if (inTitle) {
                    titleMatched = true
                    score += 3
                }
                if (inContent) score += 1
            }
            Triple(entry, score, matchedTerms to titleMatched)
        }
        return scored
            .filter { (_, score, matched) ->
                // 関連度が極端に低いもの（語が多いのに1語しか当たらずタイトルにも無い）は落とす。
                score > 0 && (terms.size < 4 || matched.first >= 2 || matched.second)
            }
            .sortedWith(
                compareByDescending<Triple<KnowledgeEntry, Int, Pair<Int, Boolean>>> { it.second }
                    .thenByDescending { it.third.first }
                    .thenByDescending { it.first.id.toIntOrNull() ?: 0 }
            )
            .take(limit)
            .map { it.first }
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

    /** 現在のtemplate（prompts.jsonのcode_generation.template）。無ければ既定文。 */
    fun templateOf(cartridge: Cartridge): String =
        cartridge.prompts.optJSONObject("code_generation")?.optString("template")
            ?.takeIf { it.isNotBlank() } ?: DEFAULT_TEMPLATE

    /** 編集前の原本（prompts.json.orig）が残っているか。 */
    fun hasOriginalTemplate(cartridge: Cartridge): Boolean =
        File(cartridge.directory, ORIGINAL_PROMPTS_NAME).isFile

    /**
     * インストール済みカートリッジのtemplateを書き換える。
     * 元の.pcartファイル自体は触らず、展開済みフォルダーのprompts.jsonだけを更新する。
     * 初回編集時に元のprompts.jsonをprompts.json.origへ退避し、
     * manifest.jsonのpromptsハッシュも更新する（更新しないと次回読み込みで
     * SHA-256不一致になり、カートリッジが読み込めなくなるため）。
     */
    fun saveTemplate(cartridge: Cartridge, newTemplate: String): CartridgeResult {
        val dir = resolveCartridgeDir(cartridge.manifest.cartridgeId)
            ?: return CartridgeResult.Failure("不正なカートリッジIDです: ${cartridge.manifest.cartridgeId}")
        val promptsFile = File(dir, "prompts.json")
        if (!promptsFile.isFile) return CartridgeResult.Failure("prompts.json がありません")
        return try {
            val originalFile = File(dir, ORIGINAL_PROMPTS_NAME)
            if (!originalFile.exists()) promptsFile.copyTo(originalFile)
            val promptsJson = try {
                JSONObject(readTextLimited(promptsFile))
            } catch (_: Exception) {
                JSONObject()
            }
            val codeGeneration = promptsJson.optJSONObject("code_generation") ?: JSONObject()
            codeGeneration.put("template", newTemplate)
            promptsJson.put("code_generation", codeGeneration)
            writeTextAtomically(promptsFile, promptsJson.toString(2))
            val newHash = sha256(promptsFile)
            updateManifestPromptsHash(dir, newHash)
            CartridgeResult.Success(
                Cartridge(
                    cartridge.manifest.copy(promptsHash = newHash),
                    promptsJson,
                    File(dir, "knowledge.db"),
                    dir,
                ),
            )
        } catch (error: Exception) {
            CartridgeResult.Failure(
                "templateの保存に失敗しました: ${error.message ?: error.javaClass.simpleName}",
                error,
            )
        }
    }

    /** templateを編集前の原本（prompts.json.orig）に戻す。 */
    fun resetTemplate(cartridge: Cartridge): CartridgeResult {
        val dir = resolveCartridgeDir(cartridge.manifest.cartridgeId)
            ?: return CartridgeResult.Failure("不正なカートリッジIDです: ${cartridge.manifest.cartridgeId}")
        val originalFile = File(dir, ORIGINAL_PROMPTS_NAME)
        if (!originalFile.isFile) {
            return CartridgeResult.Failure("元のtemplateが残っていないため戻せません（未編集の可能性があります）")
        }
        return try {
            val promptsFile = File(dir, "prompts.json")
            writeTextAtomically(promptsFile, readTextLimited(originalFile))
            val newHash = sha256(promptsFile)
            updateManifestPromptsHash(dir, newHash)
            originalFile.delete()
            CartridgeResult.Success(
                Cartridge(
                    cartridge.manifest.copy(promptsHash = newHash),
                    JSONObject(readTextLimited(promptsFile)),
                    File(dir, "knowledge.db"),
                    dir,
                ),
            )
        } catch (error: Exception) {
            CartridgeResult.Failure(
                "templateを戻すのに失敗しました: ${error.message ?: error.javaClass.simpleName}",
                error,
            )
        }
    }

    /** manifest.jsonのhashes.promptsだけを新しい値に更新する（他の項目は保持）。 */
    private fun updateManifestPromptsHash(dir: File, newHash: String) {
        val manifestFile = File(dir, "manifest.json")
        val manifestJson = JSONObject(readTextLimited(manifestFile))
        val hashes = manifestJson.optJSONObject("hashes") ?: JSONObject()
        hashes.put("prompts", newHash)
        manifestJson.put("hashes", hashes)
        writeTextAtomically(manifestFile, manifestJson.toString(2))
    }

    /** 一時ファイルへ書いてから置き換える（書き込み途中の破損を避ける）。 */
    private fun writeTextAtomically(file: File, text: String) {
        val tmp = File(file.parentFile, file.name + ".tmp")
        tmp.writeText(text, Charsets.UTF_8)
        if (!tmp.renameTo(file)) {
            file.writeText(text, Charsets.UTF_8)
            tmp.delete()
        }
    }

    fun buildPrompt(cartridge: Cartridge, userRequest: String, knowledgeEntries: List<KnowledgeEntry>): String {
        var template = templateOf(cartridge)
        // 編集で{{user_request}}を消してしまっても質問自体は必ず届くようにする。
        if (!template.contains("{{user_request}}")) {
            template += "\n\n{{user_request}}"
        }

        val knowledge = if (knowledgeEntries.isEmpty()) {
            "（No relevant local knowledge.）"
        } else {
            knowledgeEntries.joinToString("\n\n") {
                "【${it.title}】\n${it.content}\n出典: ${it.source}"
            }
        }

        // プレースホルダは一度だけ走査する。単純なreplaceの連鎖だと
        // ユーザー入力中の{{knowledge}}まで知識に置換されてしまう。
        val placeholder = Regex("""\{\{(user_request|knowledge)\}\}""")
        return placeholder.replace(template) { match ->
            if (match.groupValues[1] == "user_request") userRequest else knowledge
        }
    }

    fun delete(cartridgeId: String): Boolean {
        // ID検証を通らないパスは削除しない（任意フォルダー削除の防止）。
        val dir = resolveCartridgeDir(cartridgeId) ?: return false
        return !dir.exists() || dir.deleteRecursively()
    }

    fun installedIds(): List<String> =
        cartridgesDirectory.listFiles()
            ?.filter { it.isDirectory && !it.name.startsWith("tmp_") && isValidCartridgeId(it.name) }
            ?.map { it.name } ?: emptyList()

    private fun validateKnowledgeDatabase(file: File) {
        val database = SQLiteDatabase.openDatabase(file.absolutePath, null, SQLiteDatabase.OPEN_READONLY)
        try {
            database.rawQuery("SELECT id, title, content, source, license FROM knowledge LIMIT 0", null).use { }
        } finally {
            database.close()
        }
    }

    /**
     * 質問文から検索語を抽出する。
     * 漢字・カタカナ・英数字の連続（ラン）だけを拾い、ひらがなの助詞などの
     * ノイズを避ける。漢字ランは全体＋2文字グラム、カタカナ・英数字は全体を語にする。
     */
    private fun makeSearchTerms(query: String): List<String> {
        val normalized = query.trim()
        if (normalized.isEmpty()) return emptyList()

        // 文字種の分類。ひらがなは助詞が多いため原則として区切り扱いにする。
        fun charClass(c: Char): Int = when {
            c in '\u3400'..'\u9fff' || c == '\u3005' -> 1 // 漢字・々
            c in '\u30a1'..'\u30ff' && c != '\u30fb' -> 2 // カタカナ（・は除く）
            c.isLetterOrDigit() && c.code < 128 -> 3 // ASCII英数字
            else -> 0
        }

        val terms = linkedSetOf<String>()
        var index = 0
        while (index < normalized.length && terms.size < 32) {
            val cls = charClass(normalized[index])
            if (cls == 0) {
                index++
                continue
            }
            var end = index
            while (end < normalized.length && charClass(normalized[end]) == cls) end++
            val run = normalized.substring(index, end)
            when (cls) {
                1 -> {
                    // 漢字ラン: 全体と2文字グラムの両方を検索語にする。
                    if (run.length >= 2) terms.add(run)
                    if (run.length == 1) terms.add(run)
                    if (run.length > 2) {
                        for (i in 0 until run.length - 1) {
                            terms.add(run.substring(i, i + 2))
                            if (terms.size >= 32) break
                        }
                    }
                }
                else -> {
                    // カタカナ・英数字ランは全体を1語にする（1文字の英数字はノイズなので除く）。
                    if (run.length >= 2 || cls == 2) terms.add(run)
                }
            }
            index = end
        }

        if (terms.isNotEmpty()) return terms.take(32)

        // ひらがなだけの質問など、ランが取れない場合は従来どおり2文字グラムに落とす。
        val fallback = linkedSetOf<String>()
        for (token in normalized.split(Regex("\\s+")).filter { it.isNotBlank() }) {
            if (token.length > 2) {
                for (i in 0 until token.length - 1) {
                    fallback.add(token.substring(i, i + 2))
                    if (fallback.size >= 32) return fallback.toList()
                }
            } else {
                fallback.add(token)
            }
        }
        return fallback.take(32)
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
            var entryCount = 0
            var extractedBytes = 0L
            val seenNames = mutableSetOf<String>()
            while (input.nextEntry.also { entry = it } != null) {
                val zipEntry = entry ?: continue
                // エントリ数・重複・展開後合計サイズに上限を設ける（ZIP爆弾対策）。
                entryCount++
                if (entryCount > MAX_ZIP_ENTRIES) {
                    throw SecurityException("ZIPのエントリ数が上限（$MAX_ZIP_ENTRIES）を超えています")
                }
                if (!seenNames.add(zipEntry.name)) {
                    throw SecurityException("ZIPに重複エントリがあります: ${zipEntry.name}")
                }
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
                output.outputStream().use { outputStream ->
                    extractedBytes += copyWithLimit(
                        input,
                        outputStream,
                        MAX_EXTRACTED_BYTES - extractedBytes,
                    )
                }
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
