package com.pocketcartridge

import com.google.android.gms.tasks.Task
import com.google.mlkit.common.model.DownloadConditions
import com.google.mlkit.nl.translate.TranslateLanguage
import com.google.mlkit.nl.translate.Translation
import com.google.mlkit.nl.translate.TranslatorOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

class OfflineTranslator {
    private val jaToEn = Translation.getClient(
        TranslatorOptions.Builder()
            .setSourceLanguage(TranslateLanguage.JAPANESE)
            .setTargetLanguage(TranslateLanguage.ENGLISH)
            .build()
    )

    private val enToJa = Translation.getClient(
        TranslatorOptions.Builder()
            .setSourceLanguage(TranslateLanguage.ENGLISH)
            .setTargetLanguage(TranslateLanguage.JAPANESE)
            .build()
    )

    // 初回のみ約30MBの翻訳辞書をダウンロード
    suspend fun ensureModelsReady() {
        val conditions = DownloadConditions.Builder().build()
        jaToEn.downloadModelIfNeeded(conditions).awaitTask()
        enToJa.downloadModelIfNeeded(conditions).awaitTask()
    }

    suspend fun toEnglish(japaneseText: String): String = jaToEn.translate(japaneseText).awaitTask()
    suspend fun toJapanese(englishText: String): String = enToJa.translate(englishText).awaitTask()
}

private suspend fun <T> Task<T>.awaitTask(): T =
    suspendCancellableCoroutine { cont ->
        addOnSuccessListener { cont.resume(it) }
        addOnFailureListener { cont.resumeWithException(it) }
    }
