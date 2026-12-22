package com.pocketcartridge

import com.google.ai.edge.litertlm.Engine
import org.json.JSONObject

enum class RetrievalMode {
    NONE,
    SEARCH,
    ALL
}

data class RetrievalPlan(
    val mode: RetrievalMode,
    val query: String = "",
)

class CartridgeRetrievalPlanner(
    private val engine: Engine,
    private val cartridgeManager: CartridgeManager,
) {
    fun createPlans(
        userQuestion: String,
        cartridges: List<Cartridge>,
    ): Map<String, RetrievalPlan> {
        if (userQuestion.isBlank() || cartridges.isEmpty()) return emptyMap()

        val isAggregationQuery = listOf(
            "一番", "最も", "比較", "ランキング", "一覧", "全部", "すべて", "少ない", "多い", "早い", "安い", "高い"
        ).any { userQuestion.contains(it) }

        if (isAggregationQuery) {
            return cartridges.associate {
                it.manifest.cartridgeId to RetrievalPlan(RetrievalMode.ALL)
            }
        }

        val overview = cartridges.joinToString("\n") { cartridge ->
            "- ${cartridge.manifest.name}: ${cartridgeManager.knowledgeOverview(cartridge)}"
        }

        val prompt = """
            ユーザーの質問に答えるため、以下の資料を検索すべきか判定してください。
            出力は必ずJSON1行のみにしてください。

            - 比較・一覧・集計が必要なら: {"mode":"all","query":""}
            - 特定の単語で検索するなら: {"mode":"search","query":"検索キーワード"}
            - 資料に全く関係ない雑談なら: {"mode":"none","query":""}

            資料一覧:
            $overview

            質問: $userQuestion
        """.trimIndent()

        return try {
            val conversation = engine.createConversation()
            val response = try {
                conversation.sendMessage(prompt).toString()
            } finally {
                conversation.close()
            }

            val jsonStart = response.indexOf('{')
            val jsonEnd = response.lastIndexOf('}')
            if (jsonStart >= 0 && jsonEnd > jsonStart) {
                val json = JSONObject(response.substring(jsonStart, jsonEnd + 1))
                val mode = when (json.optString("mode").lowercase()) {
                    "all" -> RetrievalMode.ALL
                    "none" -> RetrievalMode.NONE
                    else -> RetrievalMode.SEARCH
                }
                val query = json.optString("query", "").ifBlank { userQuestion }
                cartridges.associate { it.manifest.cartridgeId to RetrievalPlan(mode, query) }
            } else {
                fallbackSearch(userQuestion, cartridges)
            }
        } catch (_: Exception) {
            fallbackSearch(userQuestion, cartridges)
        }
    }

    private fun fallbackSearch(
        userQuestion: String,
        cartridges: List<Cartridge>,
    ): Map<String, RetrievalPlan> {
        return cartridges.associate {
            it.manifest.cartridgeId to RetrievalPlan(RetrievalMode.SEARCH, userQuestion)
        }
    }
}

/**
 * 推論を使わないルールベース判定。雑談・挨拶・計算だけの質問では
 * 知識検索を止めてコンテキスト汚染を防ぎ、比較・集計では全件、
 * それ以外は検索する。
 */
fun planRetrievalRuleBased(userQuestion: String): RetrievalMode {
    val q = userQuestion.trim()
    if (q.isEmpty()) return RetrievalMode.NONE
    val aggregation = listOf(
        "一番", "最も", "比較", "ランキング", "一覧", "全部", "すべて",
        "少ない", "多い", "早い", "安い", "高い", "合計", "平均"
    )
    if (aggregation.any { q.contains(it) }) return RetrievalMode.ALL
    val chitchat = listOf(
        "こんにちは", "こんばんは", "おはよう", "ありがとう", "お疲れ",
        "元気", "好き", "嫌い", "どう思う", "眠い", "疲れた"
    )
    if (q.length <= 30 && chitchat.any { q.contains(it) }) return RetrievalMode.NONE
    // 数字と演算子だけに近い計算質問は知識不要。
    val calcLike = q.replace(Regex("""[0-9０-９+\-*/×÷=().,%％円個本分秒時間日年月 　]"""), "")
    if (q.any { it.isDigit() } && calcLike.length <= 6) return RetrievalMode.NONE
    return RetrievalMode.SEARCH
}
