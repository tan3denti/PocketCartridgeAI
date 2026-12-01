package com.pocketcartridge

import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import java.io.File

const val DEFAULT_MAX_NUM_TOKENS = 2048
const val MIN_MAX_NUM_TOKENS = 128
const val MAX_MAX_NUM_TOKENS = 32768

/** Runs a dedicated LiteRT-LM translation model independently from the main model. */
class LiteRtTranslator(
    modelFile: File,
    maxNumTokens: Int = DEFAULT_MAX_NUM_TOKENS
) : AutoCloseable {
    private val engine: Engine = Engine(
        EngineConfig(
            modelPath = modelFile.absolutePath,
            backend = Backend.CPU(),
            maxNumTokens = maxNumTokens
        )
    ).apply {
        initialize()
    }

    fun toEnglish(japanese: String): String {
        if (japanese.isBlank()) return japanese
        return generateText(
            """
            Translate the following Japanese text into natural English. Output only the translation without any explanation.

            Japanese:
            $japanese

            English:
            """.trimIndent()
        )
    }

    fun toJapanese(english: String): String {
        if (english.isBlank()) return english
        return generateText(
            """
            以下の英語を自然な日本語に翻訳してください。解説は不要で、翻訳結果のみを出力してください。

            英語:
            $english

            日本語:
            """.trimIndent()
        )
    }

    private fun generateText(prompt: String): String {
        val conversation = engine.createConversation()
        return try {
            conversation.sendMessage(prompt).toString().trim()
        } finally {
            conversation.close()
        }
    }

    override fun close() {
        engine.close()
    }
}
