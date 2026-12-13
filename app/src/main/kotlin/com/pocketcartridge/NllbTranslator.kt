package com.pocketcartridge

import ai.djl.sentencepiece.SpTokenizer
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.LongBuffer

class NllbTranslator(modelDir: File) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val tokenizer = SpTokenizer(File(modelDir, "sentencepiece.bpe.model").toPath())
    private val encoder = env.createSession(File(modelDir, "encoder_model_quantized.onnx").absolutePath)
    private val decoder = env.createSession(File(modelDir, "decoder_model_merged_quantized.onnx").absolutePath)

    // NLLB-200 言語タグID（fairseq/HuggingFace標準マッピング）
    companion object {
        const val EOS_TOKEN_ID = 2L
        const val JPN_LANG_ID = 256079L // jpn_Jpan
        const val ENG_LANG_ID = 256047L // eng_Latn
    }

    fun toEnglish(japanese: String): String = translate(japanese, JPN_LANG_ID, ENG_LANG_ID)
    fun toJapanese(english: String): String = translate(english, ENG_LANG_ID, JPN_LANG_ID)

    private fun translate(text: String, srcLangId: Long, tgtLangId: Long): String {
        val processor = tokenizer.processor
        // 1. テキストをサブワードIDへ変換（先頭にソース言語ID、末尾にEOS）
        val pieces = processor.encode(text)
        val inputIds = LongArray(pieces.size + 2)
        inputIds[0] = srcLangId
        for (i in pieces.indices) {
            // SentencePieceのIDはHuggingFace版NLLBでは+1オフセットされる
            inputIds[i + 1] = processor.pieceToId(pieces[i]).toLong() + 1L
        }
        inputIds[inputIds.lastIndex] = EOS_TOKEN_ID

        val attentionMask = LongArray(inputIds.size) { 1L }
        val shape = longArrayOf(1, inputIds.size.toLong())

        // 2. Encoder 実行
        val encInputs = mapOf(
            "input_ids" to OnnxTensor.createTensor(env, LongBuffer.wrap(inputIds), shape),
            "attention_mask" to OnnxTensor.createTensor(env, LongBuffer.wrap(attentionMask), shape)
        )
        val encOut = encoder.run(encInputs)
        val hiddenStates = encOut[0] as OnnxTensor

        // 3. Decoder 自己回帰生成ループ（最大256トークン）
        val generated = mutableListOf(EOS_TOKEN_ID, tgtLangId)
        for (step in 0 until 256) {
            val decIds = generated.toLongArray()
            val decInputs = mapOf(
                "input_ids" to OnnxTensor.createTensor(env, LongBuffer.wrap(decIds), longArrayOf(1, decIds.size.toLong())),
                "encoder_attention_mask" to encInputs["attention_mask"]!!,
                "encoder_hidden_states" to hiddenStates,
                "use_cache_branch" to OnnxTensor.createTensor(env, booleanArrayOf(false))
            )
            val decOut = decoder.run(decInputs)
            val logits = (decOut[0].value as Array<Array<FloatArray>>)[0].last()
            val nextId = logits.indices.maxByOrNull { logits[it] }?.toLong() ?: EOS_TOKEN_ID
            decOut.close()

            if (nextId == EOS_TOKEN_ID) break
            generated.add(nextId)
        }

        encOut.close()
        encInputs.values.forEach { it.close() }

        // 4. トークンIDを文字列へデコード（言語タグと特殊トークンを除外）
        val outPieces = generated.drop(2).mapNotNull { id ->
            val spId = (id - 1L).toInt()
            if (spId >= 0) processor.idToPiece(spId) else null
        }
        return processor.decode(outPieces)
    }

    override fun close() {
        encoder.close()
        decoder.close()
        tokenizer.close()
    }
}
