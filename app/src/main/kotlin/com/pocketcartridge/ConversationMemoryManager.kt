package com.pocketcartridge

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.ThinkingConfig
import org.json.JSONObject
import kotlinx.coroutines.CancellationException

/**
 * Stores the full text of completed turns locally and rebuilds a compact English memory.
 * The model can request several searches against this local archive before each answer.
 */
class ConversationMemoryManager(context: Context) :
    SQLiteOpenHelper(context.applicationContext, DATABASE_NAME, null, DATABASE_VERSION) {

    // ロード中（メモリ再構築中）の中止で、実行中の会話を止められるようにする。
    private val conversationLock = Any()
    private var activeConversation: Conversation? = null
    private var conversationClosing = false
    @Volatile
    private var cancelRequested = false

    /** 生成ターン開始時に呼ぶ。前回の中止フラグを消す。 */
    fun beginTurn() {
        cancelRequested = false
    }

    /** 実行中のメモリ再構築を中止する。close開始後の会話には触らない。 */
    fun cancelActiveConversation() {
        cancelRequested = true
        synchronized(conversationLock) {
            if (!conversationClosing) {
                runCatching { activeConversation?.cancelProcess() }
            }
        }
    }

    private fun registerConversation(conversation: Conversation) {
        synchronized(conversationLock) {
            activeConversation = conversation
            conversationClosing = false
        }
    }

    private fun closeConversation(conversation: Conversation) {
        synchronized(conversationLock) {
            if (activeConversation === conversation) {
                activeConversation = null
            }
            conversationClosing = true
        }
        runCatching { conversation.close() }
    }

    private fun throwIfCancelled() {
        if (cancelRequested) throw CancellationException("cancelled by user")
    }

    data class Turn(
        val id: Long,
        val userText: String,
        val assistantText: String
    )

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """CREATE TABLE conversation_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_text TEXT NOT NULL,
                assistant_text TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )""".trimIndent()
        )
        db.execSQL(
            """CREATE TABLE conversation_memory (
                id INTEGER PRIMARY KEY CHECK(id = 1),
                memory_text TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            )""".trimIndent()
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        // Version 1 is the initial schema. Future schema changes should be migrated here.
    }

    fun loadMemory(): String {
        val db = readableDatabase
        db.rawQuery(
            "SELECT memory_text FROM conversation_memory WHERE id = 1",
            null
        ).use { cursor ->
            return if (cursor.moveToFirst()) cursor.getString(0).orEmpty() else ""
        }
    }

    /** Deletes all stored turns and the compact memory (chat reset). */
    fun clearAll() {
        val db = writableDatabase
        db.delete("conversation_turns", null, null)
        db.delete("conversation_memory", null, null)
    }

    fun saveTurn(userText: String, assistantText: String) {
        val values = ContentValues().apply {
            put("user_text", userText)
            put("assistant_text", assistantText)
            put("created_at", System.currentTimeMillis())
        }
        writableDatabase.insert("conversation_turns", null, values)
    }

    private fun saveMemory(memoryText: String) {
        val values = ContentValues().apply {
            put("id", 1)
            put("memory_text", memoryText)
            put("updated_at", System.currentTimeMillis())
        }
        writableDatabase.insertWithOnConflict(
            "conversation_memory",
            null,
            values,
            SQLiteDatabase.CONFLICT_REPLACE
        )
    }

    private fun recentTurns(limit: Int): List<Turn> {
        val result = mutableListOf<Turn>()
        readableDatabase.rawQuery(
            "SELECT id, user_text, assistant_text FROM conversation_turns ORDER BY id DESC LIMIT ?",
            arrayOf(limit.toString())
        ).use { cursor ->
            while (cursor.moveToNext()) {
                result.add(
                    Turn(
                        id = cursor.getLong(0),
                        userText = cursor.getString(1).orEmpty(),
                        assistantText = cursor.getString(2).orEmpty()
                    )
                )
            }
        }
        return result.asReversed()
    }

    private fun searchHistory(queries: List<String>, maxResults: Int): List<Turn> {
        val usableQueries = queries
            .map { it.trim().take(80) }
            .filter { it.length >= 2 }
            .distinct()
        if (usableQueries.isEmpty()) return emptyList()

        // 全履歴をメモリに読まず、SQL側でLIKEフィルタして上限を付ける。
        val where = usableQueries.joinToString(" OR ") {
            "(user_text LIKE ? ESCAPE '\\' OR assistant_text LIKE ? ESCAPE '\\')"
        }
        val args = usableQueries.flatMap { query ->
            val pattern = "%" + query.replace("\\", "\\\\")
                .replace("%", "\\%").replace("_", "\\_") + "%"
            listOf(pattern, pattern)
        }.toTypedArray()
        val candidates = mutableListOf<Turn>()
        readableDatabase.rawQuery(
            "SELECT id, user_text, assistant_text FROM conversation_turns " +
                "WHERE $where ORDER BY id DESC LIMIT 200",
            args
        ).use { cursor ->
            while (cursor.moveToNext()) {
                candidates.add(
                    Turn(
                        id = cursor.getLong(0),
                        userText = cursor.getString(1).orEmpty(),
                        assistantText = cursor.getString(2).orEmpty()
                    )
                )
            }
        }

        return candidates.mapNotNull { turn ->
            val combined = "${turn.userText}\n${turn.assistantText}"
            val score = usableQueries.count { query -> combined.contains(query, ignoreCase = true) }
            if (score > 0) turn to score else null
        }
            .sortedWith(compareByDescending<Pair<Turn, Int>> { it.second }.thenByDescending { it.first.id })
            .take(maxResults)
            .map { it.first }
    }

    /**
     * Called before every user-facing answer. It loads the previous memory, lets the model
     * plan optional archive searches, then rewrites and stores the complete memory in English.
     * The rewrite's output-token ceiling is exactly one fifth of the configured context limit.
     */
    fun rebuildMemoryForTurn(
        engine: Engine,
        maxNumTokens: Int,
        currentUserMessage: String
    ): String {
        val previousMemory = loadMemory()
        val recent = recentTurns(4)
        val memoryTokenBudget = (maxNumTokens / 5).coerceAtLeast(1)

        val searchQueries = if (recent.isEmpty()) {
            emptyList()
        } else {
            planSearchQueries(
                engine = engine,
                currentUserMessage = currentUserMessage,
                previousMemory = previousMemory,
                recentTurns = recent,
                outputTokenBudget = minOf(memoryTokenBudget, 96).coerceAtLeast(1)
            )
        }

        val recentIds = recent.map { it.id }.toSet()
        val retrievedHistory = searchHistory(searchQueries, maxResults = 3)
            .filterNot { it.id in recentIds }

        val recentText = recent.joinToString("\n\n") { turn ->
            "User: ${turn.userText.take(300)}\nAssistant: ${turn.assistantText.take(450)}"
        }.ifBlank { "No previous turns." }

        val retrievedText = retrievedHistory.joinToString("\n\n") { turn ->
            "User: ${turn.userText.take(200)}\nAssistant: ${turn.assistantText.take(250)}"
        }.ifBlank { "No relevant archived turns were found." }

        val memoryPrompt = """
            Rewrite the entire persistent memory for a local AI assistant. Write in English only.
            Keep it concise and factual. Do not include hidden reasoning or invent missing facts.
            Preserve the active task, important user requirements, decisions, unresolved items,
            and a short summary of the latest turns. Include retrieved history only when useful.
            Output these three headings exactly: CURRENT TASK, RECENT SUMMARY, RETRIEVED HISTORY.
            The output limit is $memoryTokenBudget tokens. Keep the memory comfortably below the limit.

            PREVIOUS MEMORY:
            ${previousMemory.ifBlank { "No previous memory." }}

            RECENT TURNS:
            $recentText

            OPTIONAL RETRIEVED HISTORY:
            $retrievedText

            CURRENT USER MESSAGE:
            $currentUserMessage

            Write the complete replacement memory now. English only.
        """.trimIndent()

        throwIfCancelled()
        val conversation = engine.createConversation()
        registerConversation(conversation)
        val rewrittenMemory = try {
            // createConversation()〜登録の間に中止されていた場合、
            // cancelProcess()は届いていないので、生成に入る前にここで止める。
            throwIfCancelled()
            conversation.sendMessage(
                memoryPrompt,
                maxOutputToken = memoryTokenBudget,
                thinkingConfig = ThinkingConfig(
                    enableThinking = false,
                    thinkingTokenBudget = 0
                )
            ).toString().trim()
        } finally {
            closeConversation(conversation)
        }
        throwIfCancelled()

        if (rewrittenMemory.isNotBlank()) {
            saveMemory(rewrittenMemory)
            return rewrittenMemory
        }
        return previousMemory
    }

    private fun planSearchQueries(
        engine: Engine,
        currentUserMessage: String,
        previousMemory: String,
        recentTurns: List<Turn>,
        outputTokenBudget: Int
    ): List<String> {
        val recentText = recentTurns.joinToString("\n") { turn ->
            "User: ${turn.userText.take(250)}\nAssistant: ${turn.assistantText.take(250)}"
        }
        val prompt = """
            You plan searches in this app's private local conversation archive.
            Decide whether earlier conversation details are needed to answer the current request.
            Return JSON only, in this exact shape: {"queries":["phrase one","phrase two"]}.
            Return up to four short search phrases, written in the language used in the archived
            conversation. Prefer distinctive names, technical terms, or exact phrases likely to
            appear in earlier messages. Do not invent facts. Return an empty array when no history
            search is useful. Search only this conversation archive, never the web.

            CURRENT REQUEST:
            $currentUserMessage

            CURRENT MEMORY:
            ${previousMemory.take(1800)}

            RECENT DIALOGUE:
            $recentText
        """.trimIndent()

        throwIfCancelled()
        val conversation = engine.createConversation()
        registerConversation(conversation)
        val raw = try {
            // createConversation()〜登録の間に中止されていた場合、
            // cancelProcess()は届いていないので、生成に入る前にここで止める。
            throwIfCancelled()
            conversation.sendMessage(
                prompt,
                maxOutputToken = outputTokenBudget,
                thinkingConfig = ThinkingConfig(
                    enableThinking = false,
                    thinkingTokenBudget = 0
                )
            ).toString()
        } catch (_: Exception) {
            // 中止による例外は握りつぶさず、再構築自体を止める。
            throwIfCancelled()
            return emptyList()
        } finally {
            closeConversation(conversation)
        }

        return try {
            val jsonStart = raw.indexOf('{')
            val jsonEnd = raw.lastIndexOf('}')
            if (jsonStart < 0 || jsonEnd <= jsonStart) return emptyList()
            val json = JSONObject(raw.substring(jsonStart, jsonEnd + 1))
            val array = json.optJSONArray("queries") ?: return emptyList()
            (0 until minOf(array.length(), 4)).mapNotNull { index ->
                array.optString(index)
                    .takeIf { it.isNotBlank() && it != "null" }
            }
        } catch (_: Exception) {
            emptyList()
        }
    }

    companion object {
        private const val DATABASE_NAME = "pocketcartridge_conversation_memory.db"
        private const val DATABASE_VERSION = 1
    }
}
