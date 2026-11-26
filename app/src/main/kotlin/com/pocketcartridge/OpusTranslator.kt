package com.pocketcartridge

import ai.djl.sentencepiece.SpTokenizer
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import org.json.JSONObject
import java.io.File
import java.nio.LongBuffer

class OpusTranslator(modelDir: File) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()

    private val jaEn = MarianPair(
        env = env,
        encoderFile = File(modelDir, "ja_en_encoder.onnx"),
        decoderFile = File(modelDir, "ja_en_decoder.onnx"),
        srcSpmFile = File(modelDir, "ja_en_source.spm"),
        tgtSpmFile = File(modelDir, "ja_en_target.spm"),
        vocabFile = File(modelDir, "ja_en_vocab.json")
    )

    private val enJa = MarianPair(
        env = env,
        encoderFile = File(modelDir, "en_ja_encoder.onnx"),
        decoderFile = File(modelDir, "en_ja_decoder.onnx"),
        srcSpmFile = File(modelDir, "en_ja_source.spm"),
        tgtSpmFile = File(modelDir, "en_ja_target.spm"),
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
        tgtSpmFile: File,
        vocabFile: File
    ) : AutoCloseable {
        private val encoder = env.createSession(encoderFile.absolutePath)
        private val decoder = env.createSession(decoderFile.absolutePath)
        private val srcTokenizer = SpTokenizer(srcSpmFile.toPath())
        private val tgtTokenizer = SpTokenizer(tgtSpmFile.toPath())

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
                t2i[key] = id
                i2t[id] = key
            }
            tokenToId = t2i
            idToToken = i2t
            eosId = t2i["</s>"] ?: 0L
            padId = t2i["<pad>"] ?: 65000L
            unkId = t2i["<unk>"] ?: 1L
        }

        fun translate(text: String): String {
            if (text.isBlank()) return text

            val pieces = srcTokenizer.processor.encode(text)
            val inputIds = LongArray(pieces.size + 1)
            for (i in pieces.indices) {
                inputIds[i] = tokenToId[pieces[i]] ?: unkId
            }
            inputIds[pieces.size] = eosId

            val attentionMask = LongArray(inputIds.size) { 1L }
            val shape = longArrayOf(1, inputIds.size.toLong())

            val encInputs = java.util.HashMap<String, OnnxTensor>()
            val inputIdsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(inputIds), shape)
            val attentionMaskTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(attentionMask), shape)
            encInputs.put("input_ids", inputIdsTensor)
            encInputs.put("attention_mask", attentionMaskTensor)

            val encOut = encoder.run(encInputs)
            val hiddenStates = encOut.get(0) as OnnxTensor

            val generated = mutableListOf(padId)
            for (step in 0 until 256) {
                val decIds = generated.toLongArray()
                val decInputs = java.util.HashMap<String, OnnxTensor>()
                val decIdsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(decIds), longArrayOf(1, decIds.size.toLong()))
                decInputs.put("input_ids", decIdsTensor)
                decInputs.put("encoder_attention_mask", attentionMaskTensor)
                decInputs.put("encoder_hidden_states", hiddenStates)

                var useCacheTensor: OnnxTensor? = null
                if (decoder.inputNames.contains("use_cache_branch")) {
                    useCacheTensor = OnnxTensor.createTensor(env, booleanArrayOf(false))
                    decInputs.put("use_cache_branch", useCacheTensor)
                }

                val decOut = decoder.run(decInputs)
                @Suppress("UNCHECKED_CAST")
                val logits = (decOut.get(0).value as Array<Array<FloatArray>>)[0].last()
                val nextId = logits.indices.maxByOrNull { logits[it] }?.toLong() ?: eosId
                

                decOut.close()
                decIdsTensor.close()
                useCacheTensor?.close()

                if (nextId == eosId) break
                generated.add(nextId)
            }

            encOut.close()
            inputIdsTensor.close()
            attentionMaskTensor.close()

            // サブワード記号（▁ = U+2581）をスペースに戻して文字列を復元
            return generated.drop(1)
                .mapNotNull { id -> idToToken[id] }
                .filter { tok -> tok != "<pad>" && tok != "</s>" && tok != "<unk>" }
                .joinToString("")
                .replace("\u2581", " ")
                .trim()
        }

        override fun close() {
            encoder.close()
            decoder.close()
            srcTokenizer.close()
            tgtTokenizer.close()
        }
    }
}

