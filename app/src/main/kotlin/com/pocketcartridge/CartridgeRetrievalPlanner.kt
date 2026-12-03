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

        val overview = cartridges.joinToString("\n") { cartridge ->
            buildString {
                append("cartridgeId=${cartridge.manifest.cartridgeId}\n")
                append("name=${cartridge.manifest.name}\n")
                append(cartridgeManager.knowledgeOverview(cartridge))
            }
        }

        val prompt = """
            あなたはローカル知識検索のルーターです。
            質問に対して、カートリッジごとに検索方法を決定してください。

            選択肢:
            - none: カートリッジに関係なく、検索不要
            - search: 質問に関係する少数の知識だけ検索
            - all: 比較・ランキング・集計・一覧・全件確認などで、必要な全レコードが必要

            以下のJSONだけを返してください。
            カートリッジIDをキーにし、値は
            {"mode":"none","query":""}
            {"mode":"search","query":"検索語"}
            {"mode":"all","query":""}

            質問:
            $userQuestion

            カートリッジ:
            $overview
        """.trimIndent()

        return try {
            val conversation = engine.createConversation()
            val response = try {
                conversation.sendMessage(prompt).toString()
            } finally {
                conversation.close()
            }

            parsePlans(response, cartridges)
        } catch (_: Exception) {
            cartridges.associate {
                it.manifest.cartridgeId to RetrievalPlan(RetrievalMode.NONE)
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
