package com.pocketcartridge

import android.database.sqlite.SQLiteDatabase
import com.google.ai.edge.litertlm.Engine
import org.json.JSONObject

/** Per-question retrieval planner. A malformed model response intentionally falls back to no retrieval. */
class CartridgeRetrievalPlanner(private val engine: Engine, private val manager: CartridgeManager) {
    enum class Mode { NONE, SEARCH, ALL }

    data class Plan(val mode: Mode, val query: String)

    fun retrieve(question: String, cartridges: List<Cartridge>): Map<String, List<KnowledgeEntry>> {
        if (question.isBlank() || cartridges.isEmpty()) return emptyMap()
        val overview = cartridges.joinToString("\n") { cartridge ->
            val sources = manager.knowledgeOverview(cartridge)
            "ID=${cartridge.manifest.cartridgeId}; name=${cartridge.manifest.name}; sources=$sources"
        }
        val plan = try {
            val conversation = engine.createConversation()
            val raw = try {
                conversation.sendMessage(
                    """You are a local knowledge retrieval router. Decide separately for each cartridge whether it is relevant to the user's question.
                        Return ONLY a JSON object keyed by the exact cartridge IDs. Each value must be {"mode":"none|search|all","query":"short search terms"}.
                        Use none for unrelated/general questions. Use search for questions answerable from a few relevant records. Use all only when comparison, ranking, totals, or a complete list requires all relevant records from that cartridge. Never choose all for unrelated questions.
                        Question: $question
                        Cartridges and indexed sources:
                        $overview
                    """.trimIndent()
                ).toString()
            } finally {
                conversation.close()
            }
            parsePlans(raw, cartridges)
        } catch (_: Exception) {
            emptyMap()
        }

        return cartridges.associate { cartridge ->
            val choice = plan[cartridge.manifest.cartridgeId]
            val entries = when (choice?.mode) {
                Mode.SEARCH -> manager.searchKnowledge(cartridge, choice.query.ifBlank { question })
                Mode.ALL -> manager.allKnowledge(cartridge)
                else -> emptyList()
            }
            cartridge.manifest.cartridgeId to entries
        }
    }

    private fun parsePlans(raw: String, cartridges: List<Cartridge>): Map<String, Plan> {
        val start = raw.indexOf('{')
        val end = raw.lastIndexOf('}')
        if (start < 0 || end <= start) return emptyMap()
        val json = JSONObject(raw.substring(start, end + 1))
        return cartridges.mapNotNull { cartridge ->
            val id = cartridge.manifest.cartridgeId
            val value = json.optJSONObject(id) ?: return@mapNotNull null
            val mode = when (value.optString("mode").lowercase()) {
                "search" -> Mode.SEARCH
                "all" -> Mode.ALL
                else -> Mode.NONE
            }
            id to Plan(mode, value.optString("query", ""))
        }.toMap()
    }
}
