package com.pocketcartridge

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class OpusTranslator(modelDir: File) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()

    private val jaEn = MarianPair(
        env = env,
        encoderFile = File(modelDir, "ja_en_encoder.onnx"),
        decoderFile = File(modelDir, "ja_en_decoder.onnx"),
        srcSpmFile = File(modelDir, "ja_en_source.spm"),
        vocabFile = File(modelDir, "ja_en_vocab.json")
    )

    private val enJa = MarianPair(
        env = env,
        encoderFile = File(modelDir, "en_ja_encoder.onnx"),
        decoderFile = File(modelDir, "en_ja_decoder.onnx"),
        srcSpmFile = File(modelDir, "en_ja_source.spm"),
        vocabFile = File(modelDir, "en_ja_vocab.json")
    )

    fun toEnglish(japanese: String): String = jaEn.translate(japanese)
    fun toJapanese(english: String): String = enJa.translate(english)

    override fun close() {
        jaEn.close()
        enJa.close()
    }

    private class MarianPair(
        private val env: OrtEnvironment,
        encoderFile: File,
        decoderFile: File,
        srcSpmFile: File,
        vocabFile: File
    ) : AutoCloseable {
        private val encoder = env.createSession(encoderFile.absolutePath)
        private val decoder = env.createSession(decoderFile.absolutePath)
        private val tokenizer = PureKotlinSpmTokenizer(srcSpmFile)

        private val tokenToId: Map<String, Long>
        private val idToToken: Map<Long, String>
        private val eosId: Long
        private val padId: Long
        private val unkId: Long

        init {
            val json = JSONObject(vocabFile.readText())
            val t2i = mutableMapOf<String, Long>()
            val i2t = mutableMapOf<Long, String>()
            for (key in json.keys()) {
                val id = json.getLong(key)
                t2i.put(key, id)
                i2t.put(id, key)
            }
            tokenToId = t2i
            idToToken = i2t
            eosId = t2i.get("</s>") ?: 0L
            padId = t2i.get("<pad>") ?: eosId
            unkId = t2i.get("<unk>") ?: 1L
        }

        fun translate(text: String): String {
            if (text.isBlank()) return text

            val pieces = tokenizer.tokenize(text)
            val inputIds = LongArray(pieces.size + 1)
            for (i in pieces.indices) {
                inputIds.set(i, tokenToId.get(pieces.get(i)) ?: unkId)
            }
            inputIds.set(pieces.size, eosId)

            val attentionMask = LongArray(inputIds.size) { 1L }

            val inputIdsTensor = OnnxTensor.createTensor(env, arrayOf(inputIds))
            val attentionMaskTensor = OnnxTensor.createTensor(env, arrayOf(attentionMask))

            val encInputs = mapOf<String, OnnxTensor>(
                "input_ids" to inputIdsTensor,
                "attention_mask" to attentionMaskTensor
            )

            val encOut = encoder.run(encInputs)
            val hiddenStates = encOut.get(0) as OnnxTensor

            val generated = mutableListOf(padId)
            for (step in 0 until 256) {
                val decIds = generated.toLongArray()
                val decIdsTensor = OnnxTensor.createTensor(env, arrayOf(decIds))

                val decInputs = mutableMapOf<String, OnnxTensor>(
                    "input_ids" to decIdsTensor,
                    "encoder_attention_mask" to attentionMaskTensor,
                    "encoder_hidden_states" to hiddenStates
                )

                var useCacheTensor: OnnxTensor? = null
                if (decoder.inputNames.contains("use_cache_branch")) {
                    useCacheTensor = OnnxTensor.createTensor(env, booleanArrayOf(false))
                    decInputs.put("use_cache_branch", useCacheTensor)
                }

                val decOut = decoder.run(decInputs)
                @Suppress("UNCHECKED_CAST")
                val rawLogits = decOut.get(0).value as Array<Array<FloatArray>>
                val logits = rawLogits.get(0).last()

                // 最初のステップでは eosId / padId を選ばないように抑制する
                if (step == 0) {
                    val eosIdx = eosId.toInt()
                    val padIdx = padId.toInt()
                    if (eosIdx in logits.indices) logits.set(eosIdx, Float.NEGATIVE_INFINITY)
                    if (padIdx in logits.indices) logits.set(padIdx, Float.NEGATIVE_INFINITY)
                }

                val nextId = logits.indices.maxByOrNull { logits.get(it) }?.toLong() ?: eosId

                decOut.close()
                decIdsTensor.close()
                useCacheTensor?.close()

                if (step > 0 && nextId == eosId) break
                generated.add(nextId)
            }

            encOut.close()
            inputIdsTensor.close()
            attentionMaskTensor.close()

            return generated.drop(1)
                .mapNotNull { id -> idToToken.get(id) }
                .filter { tok -> tok != "<pad>" && tok != "</s>" && tok != "<unk>" }
                .joinToString("")
                .replace("\u2581", " ")
                .trim()
        }

        override fun close() {
            encoder.close()
            decoder.close()
        }
    }

    private class PureKotlinSpmTokenizer(spmFile: File) {
        private val pieceScores = HashMap<String, Float>()
        private var maxPieceLen = 1

        init {
            parseSpmProto(spmFile.readBytes())
        }

        fun tokenize(rawText: String): List<String> {
            val normalized = "\u2581" + rawText.trim().replace(Regex("\\s+"), " ").replace(" ", "\u2581")
            val n = normalized.length
            if (n == 0) return emptyList()

            val bestScore = FloatArray(n + 1) { Float.NEGATIVE_INFINITY }
            val bestLen = IntArray(n + 1) { 1 }
            bestScore.set(0, 0f)

            for (i in 0 until n) {
                if (bestScore.get(i) == Float.NEGATIVE_INFINITY) continue
                val limit = minOf(n, i + maxPieceLen)
                var matched = false
                for (j in (i + 1)..limit) {
                    val sub = normalized.substring(i, j)
                    val score = pieceScores.get(sub)
                    if (score != null) {
                        matched = true
                        val candidate = bestScore.get(i) + score
                        if (candidate > bestScore.get(j)) {
                            bestScore.set(j, candidate)
                            bestLen.set(j, j - i)
                        }
                    }
                }
                if (!matched) {
                    val candidate = bestScore.get(i) - 100f
                    if (candidate > bestScore.get(i + 1)) {
                        bestScore.set(i + 1, candidate)
                        bestLen.set(i + 1, 1)
                    }
                }
            }

            val result = ArrayList<String>()
            var pos = n
            while (pos > 0) {
                val len = bestLen.get(pos)
                result.add(normalized.substring(pos - len, pos))
                pos -= len
            }
            result.reverse()
            return result
        }

        private fun parseSpmProto(bytes: ByteArray) {
            val stream = ByteArrayInputStream(bytes)
            while (stream.available() > 0) {
                val tag = readVarint(stream).toInt()
                val fieldNum = tag ushr 3
                val wireType = tag and 0x07
                if (fieldNum == 1 && wireType == 2) {
                    val len = readVarint(stream).toInt()
                    val pieceBytes = ByteArray(len)
package com.pocketcartridge

import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import java.io.File

/**
 * 翻訳専用の .litertlm モデルを、メインのGemmaとは別の LiteRT-LM Engine として管理・実行するクラス
 */
class LiteRtTranslator(modelFile: File) : AutoCloseable {

    private val engine: Engine = Engine(
        EngineConfig(
            modelPath = modelFile.absolutePath,
            backend = Backend.CPU(),
            maxNumTokens = 2048
        )
    ).apply {
        initialize()
    }

    fun toEnglish(japanese: String): String {
        if (japanese.isBlank()) return japanese
        val prompt = """
            Translate the following Japanese text into natural English. Output only the translation without any explanation.
            
            Japanese:
            $japanese
            
            English:
        """.trimIndent()
        return generateText(prompt)
    }

    fun toJapanese(english: String): String {
        if (english.isBlank()) return english
        val prompt = """
            以下の英語を自然な日本語に翻訳してください。解説は不要で、翻訳結果のみを出力してください。
            
            英語:
            $english
            
            日本語:
        """.trimIndent()
        return generateText(prompt)
    }

    private fun generateText(prompt: String): String {
        val conversation = engine.createConversation()
        return try {
            val response = conversation.sendMessage(prompt)
            response.toString().trim()
        } finally {
            conversation.close()
        }
    }

    override fun close() {
        engine.close()
    }
}

