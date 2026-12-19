package com.pocketcartridge

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import java.io.File
import java.io.OutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * .pcartファイルを端末のダウンロードフォルダーへ保存する。
 *
 * minSdk 31（Android 12）以上なので、MediaStoreのDownloadsコレクションへ
 * 権限なしで書き込める。保存したファイルはファイルアプリの
 * 「ダウンロード」から取り出して共有・バックアップできる。
 */
object PcartDownloads {

    /** 作成済みの.pcartファイルをダウンロードフォルダーへコピーし、保存名を返す。 */
    fun saveFile(context: Context, source: File): String {
        require(source.isFile) { "保存するファイルが見つかりません: ${source.name}" }
        return writeToDownloads(context, source.name) { output ->
            source.inputStream().use { input -> input.copyTo(output) }
        }
    }

    /**
     * インストール済みカートリッジ（展開済みフォルダー）を
     * .pcart（ZIP）へ再パックしてダウンロードフォルダーへ保存し、保存名を返す。
     */
    fun saveInstalledCartridge(context: Context, cartridge: Cartridge): String {
        val safeName = cartridge.manifest.name
            .replace(Regex("[\\\\/:*?\"<>|]"), "_")
            .ifBlank { cartridge.manifest.cartridgeId }
        return writeToDownloads(context, "$safeName.pcart") { output ->
            ZipOutputStream(output.buffered()).use { zip ->
                cartridge.directory.walkTopDown()
                    .filter { it.isFile && it.name != "prompts.json.orig" && !it.name.endsWith(".tmp") }
                    .sortedBy { it.relativeTo(cartridge.directory).invariantSeparatorsPath }
                    .forEach { file ->
                        val entryName = file.relativeTo(cartridge.directory).invariantSeparatorsPath
                        zip.putNextEntry(ZipEntry(entryName))
                        file.inputStream().use { input -> input.copyTo(zip) }
                        zip.closeEntry()
                    }
            }
        }
    }

    private fun writeToDownloads(
        context: Context,
        displayName: String,
        write: (OutputStream) -> Unit,
    ): String {
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, displayName)
            put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
            put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val uri: Uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            ?: error("ダウンロードフォルダーにファイルを作成できませんでした")
        try {
            val output = resolver.openOutputStream(uri)
                ?: error("ダウンロードフォルダーのファイルを開けませんでした")
            output.use(write)
            val done = ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }
            resolver.update(uri, done, null, null)
        } catch (error: Exception) {
            // 書き込みに失敗した中途半端なファイルを残さない。
            resolver.delete(uri, null, null)
            throw error
        }
        // 同名ファイルがあるとMediaStoreが「name (1).pcart」のように改名するため、
        // 実際に保存された名前を読み戻して返す。
        return queryDisplayName(context, uri) ?: displayName
    }

    private fun queryDisplayName(context: Context, uri: Uri): String? =
        context.contentResolver.query(
            uri,
            arrayOf(MediaStore.Downloads.DISPLAY_NAME),
            null,
            null,
            null,
        )?.use { cursor ->
            if (cursor.moveToFirst()) cursor.getString(0) else null
        }
}
