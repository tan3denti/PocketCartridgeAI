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

        // 比較・ランキング・集計系の質問は2Bモデルに判断させず確実にALLにする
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

        // 2Bモデルでも確実に答えられるシンプルな1階層JSONにする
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
                // JSONパース失敗時はサボらせず質問文でSEARCHする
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

            }
        }
    }

    private fun parsePlans(
        response: String,
        cartridges: List<Cartridge>,
    ): Map<String, RetrievalPlan> {
        val jsonStart = response.indexOf('{')
        val jsonEnd = response.lastIndexOf('}')
        if (jsonStart < 0 || jsonEnd <= jsonStart) return emptyMap()

        return try {
            val json = JSONObject(response.substring(jsonStart, jsonEnd + 1))

            cartridges.mapNotNull { cartridge ->
                val id = cartridge.manifest.cartridgeId
                val planJson = json.optJSONObject(id) ?: return@mapNotNull null

                val mode = when (planJson.optString("mode").lowercase()) {
                    "search" -> RetrievalMode.SEARCH
                    "all" -> RetrievalMode.ALL
                    else -> RetrievalMode.NONE
                }

                id to RetrievalPlan(
                    mode = mode,
                    query = planJson.optString("query", ""),
                )
            }.toMap()
        } catch (_: Exception) {
            emptyMap()
        }
    }
}
