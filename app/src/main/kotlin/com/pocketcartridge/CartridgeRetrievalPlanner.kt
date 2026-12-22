package com.pocketcartridge

import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.ThinkingConfig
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
 * ルールで確実に決まる場合だけ判定し、曖昧ならnullを返す。
 * 雑談・挨拶・計算だけの質問は検索なし、数字のない比較・集計は全件、
 * 集計ワードと数字が両方ある質問（合計入りの計算文など）は曖昧として
 * カスケード先のAI判定に回す。それ以外は通常検索。
 */
fun planRetrievalRuleBased(userQuestion: String): RetrievalMode? {
    val q = userQuestion.trim()
    if (q.isEmpty()) return RetrievalMode.NONE
    val chitchat = listOf(
        "こんにちは", "こんばんは", "おはよう", "ありがとう", "お疲れ",
        "元気", "好き", "嫌い", "どう思う", "眠い", "疲れた"
    )
    if (q.length <= 30 && chitchat.any { q.contains(it) }) return RetrievalMode.NONE
    // 数字と演算子だけに近い計算質問は知識不要。
    val calcLike = q.replace(Regex("""[0-9０-９+\-*/×÷=().,%％円個本分秒時間日年月 　]"""), "")
    val hasDigit = q.any { it.isDigit() }
    if (hasDigit && calcLike.length <= 6) return RetrievalMode.NONE
    val aggregation = listOf(
        "一番", "最も", "比較", "ランキング", "一覧", "全部", "すべて",
        "少ない", "多い", "早い", "安い", "高い", "合計", "平均"
    )
    if (aggregation.any { q.contains(it) }) {
        // 集計ワード＋数字は「資料の集計」か「ただの計算文」か曖昧。
        return if (hasDigit) null else RetrievalMode.ALL
    }
    return RetrievalMode.SEARCH
}

/**
 * カスケード判定。ルールで決まれば推論なし、曖昧なときだけ
 * 同じE2Bに短いプロンプト・数トークン出力で1文字判定させる。
 * 失敗時は通常検索に倒す（知識が要る質問を取りこぼさないため）。
 */
fun planRetrievalCascade(
    engine: Engine,
    userQuestion: String,
    cartridgeNames: List<String>,
    onConversation: (Conversation?) -> Unit = {},
): RetrievalMode {
    planRetrievalRuleBased(userQuestion)?.let { return it }
    val prompt = """
        資料「${cartridgeNames.joinToString("、")}」について、質問への答え方を1文字で判定してください。
        A: 資料全体の集計・比較が必要
        S: 資料の一部を検索すればよい
        N: 資料は不要（雑談・計算だけ）
        質問: $userQuestion
        判定（A/S/Nの1文字のみ）:
    """.trimIndent()
    return try {
        val conversation = engine.createConversation()
        onConversation(conversation)
        try {
            val raw = conversation.sendMessage(
                prompt,
                maxOutputToken = 8,
                thinkingConfig = ThinkingConfig(
                    enableThinking = false,
                    thinkingTokenBudget = 0
                )
            ).toString().trim().uppercase()
            when {
                raw.startsWith("A") -> RetrievalMode.ALL
                raw.startsWith("N") -> RetrievalMode.NONE
                else -> RetrievalMode.SEARCH
            }
        } finally {
            onConversation(null)
            conversation.close()
        }
    } catch (_: Exception) {
        RetrievalMode.SEARCH
    }
}
