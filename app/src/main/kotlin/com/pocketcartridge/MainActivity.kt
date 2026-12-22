package com.pocketcartridge

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import androidx.annotation.DrawableRes
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.atomic.AtomicBoolean

data class ChatMessage(
    val isUser: Boolean,
    val text: String,
    val thought: String? = null,
    val wasTruncated: Boolean = false,
    val isStreaming: Boolean = false,
    // ユーザーが添付した画像のファイルパス（Gemmaの画像入力用）。
    val imagePath: String? = null
)

private enum class ResponseMode(val label: String, val preferenceValue: String) {
    FAST("高速", "fast"),
    THINKING("思考", "thinking");

    companion object {
        fun fromPreference(value: String?): ResponseMode {
            // 旧設定値や不明な値は「高速」に戻す。
            return values().firstOrNull { it.preferenceValue == value } ?: FAST
        }
    }
}

// Gemma生成パラメータの既定値（SamplerConfig）。
private const val DEFAULT_TEMPERATURE = 1.0f
private const val DEFAULT_TOP_P = 0.95f
private const val DEFAULT_TOP_K = 64

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { MaterialTheme { GemmaChatScreen() } }
    }
}

@Composable
private fun GemmaChatScreen() {
    val context = LocalContext.current
    val clipboard = LocalClipboardManager.current
    val focusManager = LocalFocusManager.current
    val scope = rememberCoroutineScope()
    val mainModelFile = remember { File(context.filesDir, "gemma-4-E2B-it.litertlm") }
    val translatorModelFile = remember { File(context.filesDir, "translator.litertlm") }
    val cartridgeManager = remember { CartridgeManager(context) }
    val conversationMemoryManager = remember(context.applicationContext) {
        ConversationMemoryManager(context.applicationContext)
    }
    val appPreferences = remember(context) {
        context.getSharedPreferences("skilldock_settings", Context.MODE_PRIVATE)
    }
    val savedMaxNumTokens = remember(appPreferences) {
        appPreferences.getInt("gemma_max_num_tokens", DEFAULT_MAX_NUM_TOKENS)
            .coerceIn(MIN_MAX_NUM_TOKENS, MAX_MAX_NUM_TOKENS)
    }

    var maxNumTokens by remember { mutableIntStateOf(savedMaxNumTokens) }
    var maxTokensInput by remember { mutableStateOf(savedMaxNumTokens.toString()) }
    var maxTokensError by remember { mutableStateOf("") }
    var showMaxTokensDialog by remember { mutableStateOf(false) }
    var engine by remember { mutableStateOf<Engine?>(null) }
    var translator by remember { mutableStateOf<LiteRtTranslator?>(null) }
    var statusText by remember { mutableStateOf("未起動：Gemmaモデルを選択してください（翻訳モデルは任意）") }
    var cartridgeFeedback by remember { mutableStateOf("フォルダーから作成するか、.pcartファイルを追加できます。") }
    var inputText by remember { mutableStateOf("") }
    // 送信待ちの添付画像（アプリ内へコピー済みのファイルパス）。
    var pendingImagePath by remember { mutableStateOf<String?>(null) }
    // 画像入力（vision）が使えるモデルかどうか。初期化失敗時はfalseにして
    // テキスト専用として起動し直す。
    var visionAvailable by remember { mutableStateOf(true) }
    var isBusy by remember { mutableStateOf(false) }
    var showResetDialog by remember { mutableStateOf(false) }
    var filesChanged by remember { mutableIntStateOf(0) }
    var useTranslation by remember { mutableStateOf(false) }
    var responseMode by remember(appPreferences) {
        mutableStateOf(
            ResponseMode.fromPreference(
                appPreferences.getString("response_mode", ResponseMode.FAST.preferenceValue)
            )
        )
    }
    var showCartridgeDialog by remember { mutableStateOf(false) }
    // template編集中のカートリッジIDと下書き（ロールプレイ等に使う）。
    var editingTemplateId by remember { mutableStateOf<String?>(null) }
    var templateDraft by remember { mutableStateOf("") }
    var showSettingsDialog by remember { mutableStateOf(false) }
    var showLicensesDialog by remember { mutableStateOf(false) }
    // 設定の各セクションの開閉状態（閉じると見出しだけになる）。
    var settingsParamsExpanded by remember { mutableStateOf(true) }
    var settingsModelExpanded by remember { mutableStateOf(true) }
    var settingsMemoryExpanded by remember { mutableStateOf(true) }
    var settingsLicenseExpanded by remember { mutableStateOf(true) }
    var showModeSheet by remember { mutableStateOf(false) }
    val chatListState = rememberLazyListState()
    // 下端に追従するか。ユーザーが上にスクロールして読んでいる間は止める。
    var followBottom by remember { mutableStateOf(true) }
    var isAutoScrolling by remember { mutableStateOf(false) }
    val messages = remember { mutableStateListOf<ChatMessage>() }
    // 回答ごとのThinking展開状態を個別に管理する。
    val expandedThoughts = remember { mutableStateMapOf<Int, Boolean>() }
    // 生成中かどうか（モデル読み込み等のisBusyとは分ける。生成中も入力はできる）。
    var isGenerating by remember { mutableStateOf(false) }
    var generationJob by remember { mutableStateOf<Job?>(null) }
    var activeConversation by remember { mutableStateOf<Conversation?>(null) }
    // 中止要求はIOスレッドからも読むのでAtomicBooleanで持つ。
    // 以前はCompose stateで、しかもどこからも読まれていなかったため、
    // ロード中（メモリ再構築中）に中止を押しても生成が止まらなかった。
    val cancelRequested = remember { AtomicBoolean(false) }
    // cancelProcess()とconversation.close()が同時に走るとネイティブ側で
    // 落ちる恐れがあるので、close開始後はcancelProcess()を呼ばないよう守る。
    val conversationLock = remember { Any() }
    val conversationClosing = remember { AtomicBoolean(false) }
    // Gemmaの生成パラメータ（SamplerConfigに渡す）。設定画面で調整・保存する。
    var temperature by remember(appPreferences) {
        mutableFloatStateOf(appPreferences.getFloat("gemma_temperature", DEFAULT_TEMPERATURE))
    }
    var topP by remember(appPreferences) {
        mutableFloatStateOf(appPreferences.getFloat("gemma_top_p", DEFAULT_TOP_P))
    }
    var topK by remember(appPreferences) {
        mutableIntStateOf(appPreferences.getInt("gemma_top_k", DEFAULT_TOP_K))
    }
    val installedCartridges = remember { mutableStateListOf<Cartridge>() }
    val activeCartridgeIds = remember { mutableStateListOf<String>() }

    fun refreshCartridges(autoSelectNewId: String? = null) {
        val loaded = cartridgeManager.installedIds().mapNotNull { id ->
            (cartridgeManager.loadInstalled(id) as? CartridgeResult.Success)?.cartridge
        }
        installedCartridges.clear()
        installedCartridges.addAll(loaded)
        val loadedIds = loaded.map { it.manifest.cartridgeId }.toSet()
        activeCartridgeIds.retainAll(loadedIds)
        if (autoSelectNewId != null && autoSelectNewId in loadedIds && autoSelectNewId !in activeCartridgeIds) {
            activeCartridgeIds.add(autoSelectNewId)
        }
    }

    LaunchedEffect(Unit) { refreshCartridges() }

    // 賢い追従: ユーザーがスクロールし始めたら即座に追従を止める
    // （生成中のチャンク更新で最下部へ引き戻されないように）。
    // スクロールが止まった時点で一番下にいれば追従を再開する。
    LaunchedEffect(chatListState) {
        snapshotFlow { chatListState.isScrollInProgress }
            .collect { scrolling ->
                if (scrolling && !isAutoScrolling) {
                    followBottom = false
                } else if (!scrolling && !chatListState.canScrollForward) {
                    followBottom = true
                }
            }
    }

    // 新メッセージ・ストリーミング生成中は下端へ追従する。
    val lastMessage = messages.lastOrNull()
    LaunchedEffect(messages.size, lastMessage?.text?.length, lastMessage?.thought?.length) {
        if (followBottom && !chatListState.isScrollInProgress && messages.isNotEmpty()) {
            isAutoScrolling = true
            try {
                chatListState.scrollToItem(messages.lastIndex, Int.MAX_VALUE)
            } finally {
                isAutoScrolling = false
            }
        }
    }

    fun selectResponseMode(mode: ResponseMode) {
        responseMode = mode
        appPreferences.edit()
            .putString("response_mode", mode.preferenceValue)
            .apply()
    }

    DisposableEffect(Unit) {
        onDispose {
            engine?.close()
            translator?.close()
        }
    }

    fun hasModel(file: File): Boolean {
        @Suppress("UNUSED_EXPRESSION")
        filesChanged
        return file.isFile && file.length() > 0L
    }

    suspend fun loadTranslator(requestedMaxNumTokens: Int = maxNumTokens) {
        if (!hasModel(translatorModelFile)) return
        statusText = "翻訳モデルを読み込み中..."
        val newTranslator = withContext(Dispatchers.IO) {
            LiteRtTranslator(translatorModelFile, requestedMaxNumTokens)
        }
        val previousTranslator = translator
        translator = newTranslator
        previousTranslator?.close()
        useTranslation = true
        statusText = "翻訳モデル準備完了（最大トークン: $requestedMaxNumTokens）"
    }

    suspend fun loadMainModel(requestedMaxNumTokens: Int = maxNumTokens): Boolean {
        if (!hasModel(mainModelFile)) {
            statusText = "Gemmaモデルが未選択です"
            return false
        }
        return try {
            statusText = "Gemmaモデルを読み込み中..."
            val (newEngine, visionOk) = withContext(Dispatchers.IO) {
                // まず画像入力（vision）有効で初期化する。テキスト専用モデル等で
                // 失敗したら、vision無しで起動し直してテキストチャットは使えるようにする。
                val candidate = Engine(
                    EngineConfig(
                        modelPath = mainModelFile.absolutePath,
                        backend = Backend.CPU(),
                        visionBackend = Backend.CPU(),
                        maxNumTokens = requestedMaxNumTokens,
                        maxNumImages = 1
                    )
                )
                try {
                    candidate.initialize()
                    // テキスト専用モデル（Llama等）はvision有効でも初期化は通るが、
                    // 会話作成時に tflitevisionencoder が無くて失敗する。
                    // ここで会話を1つ作って閉じ、使えるか確かめてから採用する。
                    candidate.createConversation(
                        ConversationConfig(
                            samplerConfig = SamplerConfig(
                                topK = topK,
                                topP = topP.toDouble(),
                                temperature = temperature.toDouble()
                            )
                        )
                    ).close()
                    candidate to true
                } catch (error: Exception) {
                    candidate.close()
                    val fallback = Engine(
                        EngineConfig(
                            modelPath = mainModelFile.absolutePath,
                            backend = Backend.CPU(),
                            maxNumTokens = requestedMaxNumTokens
                        )
                    )
                    try {
                        fallback.initialize()
                        fallback to false
                    } catch (fallbackError: Exception) {
                        fallback.close()
                        throw fallbackError
                    }
                }
            }
            visionAvailable = visionOk
            // 新しいEngineの初期化に成功してから旧Engineを閉じる。
            val previousEngine = engine
            engine = newEngine
            previousEngine?.close()
            statusText = "Gemma準備完了（最大トークン: $requestedMaxNumTokens）${if (visionOk) "（画像入力可）" else "（画像入力不可: テキスト専用）"}${if (translator != null) "（翻訳モデル利用可）" else ""}"
            true
        } catch (e: Exception) {
            statusText = "Gemma初期化エラー: ${e.javaClass.simpleName}:${e.message}"
            false
        }
    }

    val mainModelPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            isBusy = true
            try {
                statusText = "Gemmaモデルをコピー中..."
                withContext(Dispatchers.IO) {
                    val input = context.contentResolver.openInputStream(uri)
                        ?: error("選択したファイルを開けません")
                    input.use { source -> FileOutputStream(mainModelFile).use { source.copyTo(it) } }
                }
                filesChanged++
                loadMainModel()
            } catch (e: Exception) {
                mainModelFile.delete()
                filesChanged++
                statusText = "Gemmaモデル読込エラー: ${e.javaClass.simpleName}:${e.message}"
            } finally {
                isBusy = false
            }
        }
    }

    val translatorPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            isBusy = true
            try {
                statusText = "翻訳モデルをコピー中..."
                withContext(Dispatchers.IO) {
                    val input = context.contentResolver.openInputStream(uri)
                        ?: error("選択したファイルを開けません")
                    input.use { source -> FileOutputStream(translatorModelFile).use { source.copyTo(it) } }
                }
                filesChanged++
                loadTranslator()
            } catch (e: Exception) {
                translatorModelFile.delete()
                filesChanged++
                translator = null
                useTranslation = false
                statusText = "翻訳モデル読込エラー: ${e.javaClass.simpleName}:${e.message}"
            } finally {
                isBusy = false
            }
        }
    }

    val imagePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            try {
                val copied = withContext(Dispatchers.IO) {
                    val mime = context.contentResolver.getType(uri) ?: ""
                    val ext = when {
                        mime.contains("png") -> "png"
                        mime.contains("webp") -> "webp"
                        else -> "jpg"
                    }
                    val dir = File(context.filesDir, "attachments").apply { mkdirs() }
                    val dest = File(dir, "img-${System.currentTimeMillis()}.$ext")
                    val input = context.contentResolver.openInputStream(uri)
                        ?: error("選択した画像を開けません")
                    input.use { source -> FileOutputStream(dest).use { source.copyTo(it) } }
                    dest
                }
                pendingImagePath = copied.absolutePath
                statusText = "画像を添付しました。質問を書いて送信してください"
            } catch (e: Exception) {
                statusText = "画像読込エラー: ${e.javaClass.simpleName}:${e.message}"
            }
        }
    }

    val folderPackPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
        if (uri == null) {
            cartridgeFeedback = "フォルダー選択がキャンセルされました。"
            return@rememberLauncherForActivityResult
        }
        scope.launch {
            isBusy = true
            cartridgeFeedback = "選択したフォルダーを読み込んでいます..."
            try {
                val result = withContext(Dispatchers.IO) { CartridgePacker.packFromTreeUri(context, uri) }
                // 作成した.pcartはダウンロードフォルダーにも保存して、共有・バックアップできるようにする。
                val downloadsNote = try {
                    val savedName = withContext(Dispatchers.IO) {
                        PcartDownloads.saveFile(context, result.pcartFile)
                    }
                    "ダウンロードフォルダーに $savedName を保存しました。"
                } catch (e: Exception) {
                    "ダウンロードフォルダーへの保存に失敗しました: ${e.message ?: e.javaClass.simpleName}"
                }
                cartridgeFeedback = "${result.fileCount}ファイルから${result.chunkCount}チャンクを作成しました。カートリッジへ追加中..."
                val installed = withContext(Dispatchers.IO) {
                    result.pcartFile.inputStream().use { cartridgeManager.install(it) }
                }
                when (installed) {
                    is CartridgeResult.Success -> {
                        refreshCartridges(installed.cartridge.manifest.cartridgeId)
                        val count = installedCartridges.size
                        cartridgeFeedback = "追加しました: ${installed.cartridge.manifest.name}（${result.fileCount}ファイル／${result.chunkCount}チャンク、合計${count}個）$downloadsNote"
                        statusText = "カートリッジ作成・追加完了"
                    }
                    is CartridgeResult.Failure -> {
                        cartridgeFeedback = "追加できませんでした: ${installed.message}"
                        statusText = cartridgeFeedback
                    }
                }
            } catch (e: Exception) {
                cartridgeFeedback = "作成に失敗しました: ${e.javaClass.simpleName}:${e.message ?: "詳細なし"}"
                statusText = cartridgeFeedback
            } finally {
                isBusy = false
            }
        }
    }

    val cartridgePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri == null) {
            cartridgeFeedback = ".pcartの選択がキャンセルされました。"
            return@rememberLauncherForActivityResult
        }
        scope.launch {
            isBusy = true
            cartridgeFeedback = "選択したカートリッジを読み込んでいます..."
            try {
                val result = withContext(Dispatchers.IO) {
                    val input = context.contentResolver.openInputStream(uri)
                        ?: error("選択したファイルを開けません")
                    input.use { cartridgeManager.install(it) }
                }
                when (result) {
                    is CartridgeResult.Success -> {
                        refreshCartridges(result.cartridge.manifest.cartridgeId)
                        cartridgeFeedback = "追加しました: ${result.cartridge.manifest.name}（合計${installedCartridges.size}個）"
                        statusText = "カートリッジを追加しました"
                    }
                    is CartridgeResult.Failure -> {
                        cartridgeFeedback = "追加できませんでした: ${result.message}"
                        statusText = cartridgeFeedback
                    }
                }
            } catch (e: Exception) {
                cartridgeFeedback = "読み込みに失敗しました: ${e.javaClass.simpleName}:${e.message ?: "詳細なし"}"
                statusText = cartridgeFeedback
            } finally {
                isBusy = false
            }
        }
    }

    if (showMaxTokensDialog) {
        AlertDialog(
            onDismissRequest = { if (!isBusy) showMaxTokensDialog = false },
            title = { Text("Gemmaの最大トークン数") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("変更を適用すると、起動中のGemma／翻訳モデルを再読み込みします。設定値は次回起動時にも使われます。")
                    OutlinedTextField(
                        value = maxTokensInput,
                        onValueChange = {
                            maxTokensInput = it.filter(Char::isDigit)
                            maxTokensError = ""
                        },
                        label = { Text("最大トークン数") },
                        singleLine = true,
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                        enabled = !isBusy
                    )
                    Text(
                        "設定可能範囲: $MIN_MAX_NUM_TOKENS ～ $MAX_MAX_NUM_TOKENS",
                        style = MaterialTheme.typography.bodySmall
                    )
                    if (maxTokensError.isNotBlank()) {
                        Text(maxTokensError, color = MaterialTheme.colorScheme.error)
                    }
                }
            },
            confirmButton = {
                TextButton(
                    enabled = !isBusy,
                    onClick = {
                        val requested = maxTokensInput.toIntOrNull()
                        if (requested == null || requested !in MIN_MAX_NUM_TOKENS..MAX_MAX_NUM_TOKENS) {
                            maxTokensError = "$MIN_MAX_NUM_TOKENS ～ $MAX_MAX_NUM_TOKENS の整数を入力してください。"
                        } else {
                            scope.launch {
                                isBusy = true
                                try {
                                    // 現在起動中のモデルだけ再読み込みし、未起動モデルは次回ロード時に適用する。
                                    val mainApplied = if (engine != null) loadMainModel(requested) else true
                                    if (mainApplied) {
                                        var translatorReloadError: Exception? = null
                                        if (translator != null && hasModel(translatorModelFile)) {
                                            try {
                                                loadTranslator(requested)
                                            } catch (error: Exception) {
                                                translatorReloadError = error
                                            }
                                        }

                                        maxNumTokens = requested
                                        appPreferences.edit()
                                            .putInt("gemma_max_num_tokens", requested)
                                            .apply()
                                        if (translatorReloadError == null) {
                                            statusText = "最大トークン数を $requested に設定しました。"
                                        } else {
                                            statusText = "最大トークン数を保存しました。翻訳モデルは再読み込みできませんでした: ${translatorReloadError.message}"
                                        }
                                        showMaxTokensDialog = false
                                    }
                                } finally {
                                    isBusy = false
                                }
                            }
                        }
                    }
                ) { Text("適用") }
            },
            dismissButton = {
                TextButton(enabled = !isBusy, onClick = { showMaxTokensDialog = false }) {
                    Text("キャンセル")
                }
            }
        )
    }

    if (showCartridgeDialog) {
        AlertDialog(
            onDismissRequest = { if (!isBusy) showCartridgeDialog = false },
            title = { Text("知識カートリッジ（選択中 ${activeCartridgeIds.size} 個、全体 ${installedCartridges.size} 個）") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            enabled = !isBusy,
                            onClick = {
                                cartridgeFeedback = "フォルダー選択画面を開いています..."
                                folderPackPicker.launch(null)
                            },
                            modifier = Modifier.weight(1f)
                        ) { Text("フォルダーから作成") }
                        OutlinedButton(
                            enabled = !isBusy,
                            onClick = {
                                cartridgeFeedback = ".pcartファイルを選択してください。"
                                cartridgePicker.launch(arrayOf("*/*"))
                            },
                            modifier = Modifier.weight(1f)
                        ) { Text(".pcartを追加") }
                    }
                    Text(cartridgeFeedback, style = MaterialTheme.typography.bodySmall)
                    if (isBusy) LinearProgressIndicator(Modifier.fillMaxWidth())
                    HorizontalDivider()
                    if (installedCartridges.isEmpty()) {
                        Text("カートリッジはまだありません。")
                    } else {
                        LazyColumn(modifier = Modifier.heightIn(max = 280.dp)) {
                            items(installedCartridges, key = { it.manifest.cartridgeId }) { cartridge ->
                                val id = cartridge.manifest.cartridgeId
                                val selected = id in activeCartridgeIds
                                Column(modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth().clickable {
                                            if (selected) activeCartridgeIds.remove(id) else activeCartridgeIds.add(id)
                                        },
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Checkbox(
                                            checked = selected,
                                            onCheckedChange = { checked ->
                                                if (checked && id !in activeCartridgeIds) activeCartridgeIds.add(id)
                                                if (!checked) activeCartridgeIds.remove(id)
                                            }
                                        )
                                        Text(cartridge.manifest.name, modifier = Modifier.weight(1f))
                                    }
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.End
                                    ) {
                                        TextButton(
                                            enabled = !isBusy && !isGenerating,
                                            onClick = {
                                                editingTemplateId = id
                                                templateDraft = cartridgeManager.templateOf(cartridge)
                                            },
                                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp),
                                            modifier = Modifier.heightIn(min = 40.dp)
                                        ) { IconText(R.drawable.ic_edit, "template") }
                                        TextButton(
                                            enabled = !isBusy,
                                            onClick = {
                                                scope.launch {
                                                    isBusy = true
                                                    try {
                                                        val savedName = withContext(Dispatchers.IO) {
                                                            PcartDownloads.saveInstalledCartridge(context, cartridge)
                                                        }
                                                        cartridgeFeedback = "ダウンロードフォルダーに $savedName を保存しました。"
                                                    } catch (e: Exception) {
                                                        cartridgeFeedback = "保存に失敗しました: ${e.javaClass.simpleName}:${e.message ?: "詳細なし"}"
                                                    } finally {
                                                        isBusy = false
                                                    }
                                                }
                                            },
                                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp),
                                            modifier = Modifier.heightIn(min = 40.dp)
                                        ) { IconText(R.drawable.ic_download, "保存") }
                                        TextButton(
                                            enabled = !isBusy,
                                            onClick = {
                                                cartridgeManager.delete(id)
                                                activeCartridgeIds.remove(id)
                                                refreshCartridges()
                                            },
                                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp),
                                            modifier = Modifier.heightIn(min = 40.dp)
                                        ) { IconText(R.drawable.ic_delete, "削除") }
                                    }
                                }
                            }
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { showCartridgeDialog = false }) { Text("閉じる") }
            }
        )
    }


    // prompts.jsonのtemplate編集（ロールプレイや口調指定などに使う）。
    val editingCartridge = installedCartridges.firstOrNull { it.manifest.cartridgeId == editingTemplateId }
    if (editingCartridge != null) {
        AlertDialog(
            onDismissRequest = { if (!isBusy) editingTemplateId = null },
            title = { Text("template編集: ${editingCartridge.manifest.name}") },
            text = {
                Column(
                    modifier = Modifier.verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        "生成のたびにこのtemplateが使われます。ロールプレイや口調の指定もここに書けます。" +
                            "選択中カートリッジが複数ある場合は先頭のtemplateが使われます。",
                        style = MaterialTheme.typography.bodySmall
                    )
                    Text(
                        "プレースホルダ:\n{{user_request}} = あなたのメッセージ\n{{knowledge}} = 検索で見つかった知識（無いときは「関連するローカル知識はありません」）",
                        style = MaterialTheme.typography.bodySmall
                    )
                    // 内蔵テンプレート。押すと編集欄に入るだけで、保存するまで反映されない。
                    Text(
                        "内蔵テンプレート（押すと編集欄に入ります）:",
                        style = MaterialTheme.typography.bodySmall
                    )
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        TextButton(
                            enabled = !isBusy,
                            onClick = { templateDraft = CartridgeManager.DEFAULT_TEMPLATE },
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                            modifier = Modifier.heightIn(min = 40.dp)
                        ) { IconText(R.drawable.ic_menu_book, "通常用") }
                        TextButton(
                            enabled = !isBusy,
                            onClick = { templateDraft = CartridgeManager.ROLEPLAY_TEMPLATE },
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                            modifier = Modifier.heightIn(min = 40.dp)
                        ) { IconText(R.drawable.ic_theater_comedy, "ロールプレイ用") }
                    }
                    OutlinedTextField(
                        value = templateDraft,
                        onValueChange = { templateDraft = it },
                        modifier = Modifier.fillMaxWidth().heightIn(min = 180.dp, max = 320.dp),
                        minLines = 8,
                        placeholder = { Text("例: あなたは海賊船長です。語尾に「〜じゃ」を付けて答えてください。\n\n{{user_request}}\n\n{{knowledge}}") }
                    )
                    if (!templateDraft.contains("{{user_request}}")) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(
                                painterResource(R.drawable.ic_warning),
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.error,
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(Modifier.width(6.dp))
                            Text(
                                "{{user_request}} が無いため、保存してもメッセージは末尾に自動で付け足されます。",
                                color = MaterialTheme.colorScheme.error,
                                style = MaterialTheme.typography.bodySmall
                            )
                        }
                    }
                    if (cartridgeManager.hasOriginalTemplate(editingCartridge)) {
                        Text(
                            "編集済みです。「元に戻す」で元のtemplateに戻せます。",
                            style = MaterialTheme.typography.bodySmall
                        )
                    }
                }
            },
            confirmButton = {
                TextButton(
                    enabled = !isBusy && !isGenerating && templateDraft.isNotBlank(),
                    onClick = {
                        val target = editingCartridge
                        val draft = templateDraft
                        scope.launch {
                            isBusy = true
                            try {
                                val result = withContext(Dispatchers.IO) {
                                    cartridgeManager.saveTemplate(target, draft)
                                }
                                when (result) {
                                    is CartridgeResult.Success -> {
                                        refreshCartridges()
                                        cartridgeFeedback = "templateを保存しました: ${target.manifest.name}（次回生成から有効）"
                                        editingTemplateId = null
                                    }
                                    is CartridgeResult.Failure ->
                                        cartridgeFeedback = result.message
                                }
                            } finally {
                                isBusy = false
                            }
                        }
                    }
                ) { IconText(R.drawable.ic_save, "保存") }
            },
            dismissButton = {
                Row {
                    if (cartridgeManager.hasOriginalTemplate(editingCartridge)) {
                        TextButton(
                            enabled = !isBusy && !isGenerating,
                            onClick = {
                                val target = editingCartridge
                                scope.launch {
                                    isBusy = true
                                    try {
                                        val result = withContext(Dispatchers.IO) {
                                            cartridgeManager.resetTemplate(target)
                                        }
                                        when (result) {
                                            is CartridgeResult.Success -> {
                                                refreshCartridges()
                                                templateDraft = cartridgeManager.templateOf(result.cartridge)
                                                cartridgeFeedback = "templateを元に戻しました: ${target.manifest.name}"
                                            }
                                            is CartridgeResult.Failure ->
                                                cartridgeFeedback = result.message
                                        }
                                    } finally {
                                        isBusy = false
                                    }
                                }
                            }
                        ) { IconText(R.drawable.ic_undo, "元に戻す") }
                    }
                    TextButton(
                        enabled = !isBusy,
                        onClick = { editingTemplateId = null }
                    ) { Text("キャンセル") }
                }
            }
        )
    }

    if (showResetDialog) {
        AlertDialog(
            onDismissRequest = { showResetDialog = false },
            title = { Text("リセットしますか？") },
            text = { Text("会話メモリとチャット履歴をすべて消します。この操作は元に戻せません。") },
            confirmButton = {
                TextButton(
                    onClick = {
                        showResetDialog = false
                        scope.launch {
                            withContext(Dispatchers.IO) {
                                conversationMemoryManager.clearAll()
                            }
                            messages.clear()
                            inputText = ""
                            statusText = "メモリとチャットをリセットしました"
                        }
                    }
                ) { Text("消してリセット") }
            },
            dismissButton = {
                TextButton(onClick = { showResetDialog = false }) { Text("キャンセル") }
            }
        )
    }

    if (showSettingsDialog) {
        AlertDialog(
            onDismissRequest = { showSettingsDialog = false },
            title = { Text("設定") },
            text = {
                Column(
                    modifier = Modifier.verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(statusText, style = MaterialTheme.typography.bodySmall)

                    // --- Gemma生成パラメータ ---
                    HorizontalDivider()
                    SettingsSectionHeader(
                        title = "Gemma生成パラメータ",
                        expanded = settingsParamsExpanded,
                        onToggle = { settingsParamsExpanded = !settingsParamsExpanded }
                    )
                    if (settingsParamsExpanded) {
                    Text("temperature: ${"%.2f".format(temperature)}（0=決定的、2=自由）")
                    Slider(
                        value = temperature,
                        onValueChange = {
                            temperature = it
                            appPreferences.edit().putFloat("gemma_temperature", it).apply()
                        },
                        valueRange = 0f..2f,
                        steps = 39
                    )
                    Text("topP: ${"%.2f".format(topP)}")
                    Slider(
                        value = topP,
                        onValueChange = {
                            topP = it
                            appPreferences.edit().putFloat("gemma_top_p", it).apply()
                        },
                        valueRange = 0.01f..1f,
                        steps = 98
                    )
                    Text("topK: $topK")
                    Slider(
                        value = topK.toFloat(),
                        onValueChange = {
                            topK = it.toInt()
                            appPreferences.edit().putInt("gemma_top_k", topK).apply()
                        },
                        valueRange = 1f..128f,
                        steps = 126
                    )
                    Text(
                        "次回の回答から反映されます。",
                        style = MaterialTheme.typography.bodySmall
                    )
                    TextButton(
                        enabled = !isBusy,
                        onClick = {
                            maxTokensInput = maxNumTokens.toString()
                            maxTokensError = ""
                            showSettingsDialog = false
                            showMaxTokensDialog = true
                        }
                    ) { Text("最大トークン数: $maxNumTokens") }
                    // このセクションだけのリセット（生成パラメータのみ）。
                    OutlinedButton(
                        onClick = {
                            temperature = DEFAULT_TEMPERATURE
                            topP = DEFAULT_TOP_P
                            topK = DEFAULT_TOP_K
                            appPreferences.edit()
                                .putFloat("gemma_temperature", DEFAULT_TEMPERATURE)
                                .putFloat("gemma_top_p", DEFAULT_TOP_P)
                                .putInt("gemma_top_k", DEFAULT_TOP_K)
                                .apply()
                        },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("生成パラメータを既定値に戻す") }
                    }

                    // --- モデル ---
                    HorizontalDivider()
                    SettingsSectionHeader(
                        title = "モデル",
                        expanded = settingsModelExpanded,
                        onToggle = { settingsModelExpanded = !settingsModelExpanded }
                    )
                    if (settingsModelExpanded) {
                    TextButton(
                        enabled = !isBusy,
                        onClick = {
                            showSettingsDialog = false
                            mainModelPicker.launch(arrayOf("*/*"))
                        }
                    ) { Text(if (hasModel(mainModelFile)) "Gemmaモデルを変更" else "Gemmaモデルを選択") }
                    TextButton(
                        enabled = !isBusy,
                        onClick = {
                            showSettingsDialog = false
                            translatorPicker.launch(arrayOf("*/*"))
                        }
                    ) { Text(if (hasModel(translatorModelFile)) "翻訳モデルを変更" else "翻訳モデルを追加") }
                    if (translator != null) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text("翻訳", modifier = Modifier.weight(1f))
                            Switch(
                                checked = useTranslation,
                                onCheckedChange = { useTranslation = it },
                                enabled = !isBusy
                            )
                        }
                    }
                    // このセクションだけのリセット（モデルファイルは消さず、翻訳をOFFに戻す）。
                    OutlinedButton(
                        onClick = { useTranslation = false },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("モデル設定をリセット（翻訳OFF）") }
                    }

                    // --- メモリとチャット ---
                    HorizontalDivider()
                    SettingsSectionHeader(
                        title = "メモリとチャット",
                        expanded = settingsMemoryExpanded,
                        onToggle = { settingsMemoryExpanded = !settingsMemoryExpanded }
                    )
                    if (settingsMemoryExpanded) {
                    TextButton(
                        enabled = !isBusy && !isGenerating,
                        onClick = {
                            showSettingsDialog = false
                            showResetDialog = true
                        }
                    ) { Text("メモリとチャットを消してリセット") }
                    }

                    // --- ライセンス ---
                    HorizontalDivider()
                    SettingsSectionHeader(
                        title = "ライセンス",
                        expanded = settingsLicenseExpanded,
                        onToggle = { settingsLicenseExpanded = !settingsLicenseExpanded }
                    )
                    if (settingsLicenseExpanded) {
                    TextButton(
                        onClick = {
                            showSettingsDialog = false
                            showLicensesDialog = true
                        }
                    ) { Text("使用アセット・著作権表示") }
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { showSettingsDialog = false }) { Text("閉じる") }
            }
        )
    }

    if (showLicensesDialog) {
        AlertDialog(
            onDismissRequest = { showLicensesDialog = false },
            title = { Text("使用アセット・著作権表示") },
            text = {
                Column(
                    modifier = Modifier.verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    LicenseEntry(
                        name = "PocketCartridgeAI",
                        license = "Apache License 2.0",
                        copyright = "Copyright 2026 tan3denti"
                    )
                    LicenseEntry(
                        name = "HTML & Webカートリッジ（html-web-v1）",
                        license = "Apache License 2.0",
                        copyright = "Copyright 2026 tan3denti"
                    )
                    LicenseEntry(
                        name = "Material Symbols（アイコン）",
                        license = "Apache License 2.0",
                        copyright = "Copyright Google LLC"
                    )
                    LicenseEntry(
                        name = "AndroidX / Jetpack Compose",
                        license = "Apache License 2.0",
                        copyright = "Copyright The Android Open Source Project"
                    )
                    LicenseEntry(
                        name = "LiteRT-LM",
                        license = "Apache License 2.0",
                        copyright = "Copyright Google LLC"
                    )
                    LicenseEntry(
                        name = "ONNX Runtime",
                        license = "MIT License",
                        copyright = "Copyright Microsoft Corporation"
                    )
                    LicenseEntry(
                        name = "SentencePiece",
                        license = "Apache License 2.0",
                        copyright = "Copyright Google LLC"
                    )
                    LicenseEntry(
                        name = "Kotlin",
                        license = "Apache License 2.0",
                        copyright = "Copyright JetBrains s.r.o."
                    )
                    Text(
                        "Gemmaモデル本体はアプリに同梱されていません。取り込んだモデルには、そのモデルの利用規約（Gemma Terms of Use等）が適用されます。",
                        style = MaterialTheme.typography.bodySmall
                    )
                    Text(
                        "各ライセンスの全文は、リポジトリのLICENSEおよびNOTICEファイルに記載しています。",
                        style = MaterialTheme.typography.bodySmall
                    )
                }
            },
            confirmButton = {
                TextButton(onClick = { showLicensesDialog = false }) { Text("閉じる") }
            }
        )
    }

    if (showModeSheet) {
        // 入力欄から引き上げる応答モード選択（高速=Thinking OFF / 思考=Thinking ON）。
        AlertDialog(
            onDismissRequest = { showModeSheet = false },
            title = { Text("応答モード") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    ResponseMode.values().forEach { mode ->
                        val description = when (mode) {
                            ResponseMode.FAST -> "高速 — Thinkingなしですぐに回答"
                            ResponseMode.THINKING -> "思考 — Thinkingしてじっくり回答"
                        }
                        val modeIcon = if (mode == ResponseMode.THINKING) {
                            R.drawable.ic_psychology
                        } else {
                            R.drawable.ic_bolt
                        }
                        if (responseMode == mode) {
                            Button(
                                onClick = { showModeSheet = false },
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                IconText(modeIcon, description)
                                Spacer(Modifier.width(6.dp))
                                ButtonIcon(R.drawable.ic_check)
                            }
                        } else {
                            OutlinedButton(
                                onClick = {
                                    selectResponseMode(mode)
                                    showModeSheet = false
                                },
                                modifier = Modifier.fillMaxWidth()
                            ) { IconText(modeIcon, description) }
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { showModeSheet = false }) { Text("閉じる") }
            }
        )
    }


    // 回答生成（新規送信と「別の回答」の両方から使う）。
    // streamingIndexのメッセージを生成中のプレースホルダーとして書き換えていく。
    fun startGeneration(userMessage: String, streamingIndex: Int, imagePath: String? = null) {
        if (isGenerating) return
        followBottom = true
        val activeCarts = installedCartridges.filter { it.manifest.cartridgeId in activeCartridgeIds }
        val translate = useTranslation && translator != null
        val activeTranslator = translator
        val activeEngine = engine
        val selectedResponseMode = responseMode
        val useThinking = selectedResponseMode == ResponseMode.THINKING
        // Thinking生成中から中身が見えるよう、最初から展開しておく。
        if (useThinking) expandedThoughts[streamingIndex] = true
        val responseModeStatus = selectedResponseMode.label
        val maxTokensForMemory = maxNumTokens
        val samplerConfig = SamplerConfig(
            topK = topK,
            topP = topP.toDouble(),
            temperature = temperature.toDouble()
        )
        if (activeEngine == null) {
            messages[streamingIndex] =
                ChatMessage(false, "エラー: エンジンが初期化されていません")
            statusText = "エラー発生"
            return
        }
        cancelRequested.set(false)
        conversationMemoryManager.beginTurn()
        // 中止時に途中までの回答を残すため、生成中の本文/Thinkingを外にも保持する。
        var partialAnswer = ""
        var partialThought: String? = null
        fun throwIfCancelled() {
            if (cancelRequested.get()) throw CancellationException("cancelled by user")
        }
        isGenerating = true
        statusText = "回答生成中（$responseModeStatus）"
        val job = scope.launch {
            try {
                val reply = withContext(Dispatchers.IO) {
                    // Rebuild compact English memory before every answer.
                    // Its output-token limit is one fifth of maxNumTokens.
                    val memoryText = try {
                        conversationMemoryManager.rebuildMemoryForTurn(
                            engine = activeEngine,
                            maxNumTokens = maxTokensForMemory,
                            currentUserMessage = userMessage
                        )
                    } catch (e: CancellationException) {
                        throw e
                    } catch (_: Exception) {
                        // 中止による例外を握りつぶして生成を続けない。
                        throwIfCancelled()
                        conversationMemoryManager.loadMemory()
                    }
                    // ロード中（メモリ再構築中）に中止されていたら、ここで止める。
                    throwIfCancelled()

                    val requestPrompt = if (activeCarts.isEmpty()) {
                        userMessage
                    } else {
                        // カートリッジ横断で知識を統合し、質問文の重複を避ける。
                        // 各カートリッジ内の順位（index）が小さいものを優先する。
                        // Planner（ルールベース）で検索要否を決める。雑談・計算では
                        // 知識を混ぜず、比較・集計では全件、それ以外は検索する。
                        val retrievalMode = planRetrievalCascade(
                            engine = activeEngine,
                            userQuestion = userMessage,
                            cartridgeNames = activeCarts.map { it.manifest.name },
                            onConversation = { conversation ->
                                synchronized(conversationLock) {
                                    activeConversation = conversation
                                    conversationClosing.set(false)
                                }
                            }
                        )
                        throwIfCancelled()
                        val ranked = activeCarts.flatMapIndexed { cartIndex, cartridge ->
                            val entries = when (retrievalMode) {
                                RetrievalMode.NONE -> emptyList()
                                RetrievalMode.ALL -> cartridgeManager.getAllKnowledge(cartridge)
                                RetrievalMode.SEARCH ->
                                    cartridgeManager.searchKnowledge(cartridge, userMessage)
                            }
                            entries
                                .mapIndexed { entryIndex, entry ->
                                    Triple(cartridge, entry, entryIndex * 100 + cartIndex)
                                }
                        }.sortedBy { it.third }

                        // 知識に使う文字数の上限。日本語は概ね1文字≒1トークンとして、
                        // 全体の約40%相当を知識に割り当てる概算。
                        val knowledgeCharBudget =
                            (maxTokensForMemory * 2 / 5).coerceAtLeast(500)
                        val seen = mutableSetOf<String>()
                        val selected = mutableListOf<KnowledgeEntry>()
                        var usedChars = 0
                        for ((cartridge, entry, _) in ranked) {
                            // 同じ知識が複数カートリッジに入っていても1回だけ使う。
                            val dedupKey = entry.title.lowercase() + "|" +
                                entry.content.replace(Regex("\\s+"), " ").take(200)
                            if (!seen.add(dedupKey)) continue
                            val annotated = entry.copy(
                                source = "${cartridge.manifest.name} / ${entry.source}"
                            )
                            val entryChars = annotated.title.length +
                                annotated.content.length + annotated.source.length + 16
                            if (usedChars + entryChars <= knowledgeCharBudget) {
                                selected.add(annotated)
                                usedChars += entryChars
                            } else if (selected.isEmpty()) {
                                // 最上位の知識だけでも入るよう、本文を切り詰めて入れる。
                                val room = (knowledgeCharBudget - 16 -
                                    annotated.title.length - annotated.source.length)
                                    .coerceAtLeast(0)
                                if (room > 0) {
                                    selected.add(
                                        annotated.copy(content = annotated.content.take(room))
                                    )
                                }
                                break
                            }
                            // 予算超過分は順位の後ろから落とす（ここでは単に採用しない）。
                        }
                        // 知識がヒットしなくてもtemplateは使う（ロールプレイや口調指定のため）。
                        // テンプレートは先頭カートリッジのものを使い、質問は1回だけ含める。
                        cartridgeManager.buildPrompt(
                            activeCarts.first(),
                            userMessage,
                            selected
                        )
                    }
                    var prompt = buildString {
                        appendLine("INTERNAL CONVERSATION MEMORY (English; context only):")
                        if (memoryText.isNotBlank()) appendLine(memoryText)
                        else appendLine("No saved memory yet.")
                        appendLine()
                        appendLine("CURRENT REQUEST:")
                        appendLine(requestPrompt)
                        appendLine()
                        appendLine("INSTRUCTIONS:")
                        appendLine("Answer in the same language as the current request. Do not expose the internal memory block.")
                        // 既知の定数を「情報不足」として計算放棄しないための指示。
                        appendLine("For questions involving well-known constants or distances (for example, the distance to the Moon), use standard approximate values instead of saying the information is missing.")
                        appendLine("If some details are ambiguous, state a reasonable assumption explicitly and still give a calculated answer. Do not end with only saying it is impossible to calculate.")
                        // 計算不要な質問で空のcalcブロックや計算注記を書かないようにする。
                        appendLine("Only include a calc block when the current request actually requires a numeric calculation. If no calculation is needed, do not include a calc block and do not mention calculations, calc blocks, or previous tasks at all; just answer the question.")
                        appendLine("Example: a proof, parity, or logic question needs no calc block, even if the conclusion is a number. Answer it directly in words; do not verify a constant such as g = 1 with calc.")
                        appendLine("Write math as plain text. Do not use LaTeX delimiters such as \$\$...\$\$ or \$...\$.")
                        // 計算はアプリ側の計算機（Calculator）で検算する。
                        appendLine("For calculations, include a fenced code block tagged calc with one assignment per line, including unit conversions (for example: distance_cm = 384400 * 1000 * 100). The app evaluates the calc block with a calculator and appends the verified results, so do not do arithmetic only in your head.")
                        // calcブロックの文法を明示する。Python風記法も計算機側で受け付ける。
                        appendLine("Calc block grammar: one statement per line, either 'name = expression' or a bare expression. Variable names are ASCII letters, digits and underscores; pi, e and tau are constants and cannot be assigned. Numbers are plain decimals or scientific notation (1.5e3); do not use thousands separators (write 384400, not 384,400; commas only separate function arguments). Always write * explicitly (2 * pi, not 2pi).")
                        appendLine("Operators: + - * / % (remainder), // (floor division, for quotients), ^ or ** (power, right-associative), parentheses, unary minus. Functions: sqrt, abs, floor, ceil, round(x) or round(x, digits), int, float, sin, cos, tan, asin, acos, atan, log, ln, log10, exp, min, max, pow, print. Angles are in radians; log and ln are natural logarithms, use log10 for base 10. A # starts a comment. math.sqrt style prefixes and full-width digits are also accepted.")
                        appendLine("Example calc block:")
                        appendLine("```calc")
                        appendLine("dividend = 473839")
                        appendLine("divisor = 3")
                        appendLine("quotient = dividend // divisor")
                        appendLine("remainder = dividend % divisor")
                        appendLine("```")
                        appendLine("The calc block is hidden from the user and only the verified results are shown, so after the block write the final answer in plain words. Do not repeat the calc block or its lines outside it.")
                        // 計算で得た数は本文に直接書かせず、{\変数名/} プレースホルダーで
                        // 書かせてシステム側が検算済みの値に置換する。本文の暗算と
                        // 検算結果が食い違う事故（本文530本 vs 検算459）を防ぐため。
                        appendLine("IMPORTANT: In the final answer, never write a number that came from the calc block directly. Instead write the variable name between double semicolons. For example, if the calc variable is final_amount, write ;;final_amount;; (exact name only, do not add any prefix such as variable_). Example sentence: The total is ;;final_amount;; yen. The app replaces each placeholder with the verified value. Numbers given in the question may be written directly.")
                        append("Use placeholders for every derived number in the answer, including intermediate results you mention.")
                    }
                    if (translate) prompt = activeTranslator!!.toEnglish(prompt)
                    throwIfCancelled()

                    // 1回分の生成。1パス目（回答+calc）と2パス目（検算を反映した
                    // 本文の書き直し）の両方から使う。中止ボタンで止められるよう
                    // activeConversationへの登録とcloseの競合回避もここで行う。
                    suspend fun generateOnce(
                        promptText: String,
                        thinking: Boolean,
                        sampler: SamplerConfig,
                        statusLabel: String,
                        keepThought: String? = null,
                        withImage: Boolean = false
                    ): Triple<String, String?, Boolean> {
                        val conversation = activeEngine.createConversation(
                            ConversationConfig(
                                samplerConfig = sampler,
                                thinkingConfig = ThinkingConfig(
                                    enableThinking = thinking,
                                    thinkingTokenBudget = if (thinking) -1 else 0
                                )
                            )
                        )
                        try {
                            synchronized(conversationLock) {
                                activeConversation = conversation
                                conversationClosing.set(false)
                            }
                            if (cancelRequested.get()) {
                                runCatching { conversation.cancelProcess() }
                                throw CancellationException("cancelled by user")
                            }
                            val answerBuilder = StringBuilder()
                            val thoughtBuilder = StringBuilder()
                            var truncated = false
                            val messageFlow = if (withImage && imagePath != null) {
                                conversation.sendMessageAsync(
                                    Contents.of(
                                        Content.ImageFile(imagePath),
                                        Content.Text(promptText)
                                    )
                                )
                            } else {
                                conversation.sendMessageAsync(promptText)
                            }
                            messageFlow.collect { chunk ->
                                chunk.channels["thought"]?.takeIf { it.isNotEmpty() }?.let { thoughtChunk ->
                                    thoughtBuilder.append(thoughtChunk)
                                    if (keepThought == null) {
                                        partialThought = thoughtBuilder.toString()
                                    }
                                    statusText = "Thinking生成中（$responseModeStatus）"
                                    messages[streamingIndex] = ChatMessage(
                                        false,
                                        answerBuilder.toString(),
                                        keepThought ?: thoughtBuilder.toString(),
                                        false,
                                        true
                                    )
                                }
                                val answerChunk = chunk.toString()
                                if (answerChunk.isNotEmpty()) {
                                    answerBuilder.append(answerChunk)
                                    partialAnswer = answerBuilder.toString()
                                    statusText = statusLabel
                                    messages[streamingIndex] = ChatMessage(
                                        false,
                                        answerBuilder.toString(),
                                        keepThought
                                            ?: thoughtBuilder.toString().takeIf { it.isNotBlank() },
                                        false,
                                        true
                                    )
                                }
                                if (readFinishReasonCompat(chunk) == "max_tokens") {
                                    truncated = true
                                }
                            }
                            return Triple(
                                answerBuilder.toString(),
                                thoughtBuilder.toString().takeIf { it.isNotBlank() },
                                thinking && truncated
                            )
                        } finally {
                            synchronized(conversationLock) {
                                if (activeConversation === conversation) {
                                    activeConversation = null
                                }
                                conversationClosing.set(true)
                            }
                            runCatching { conversation.close() }
                        }
                    }

                    val (rawAnswer, rawThought, wasTruncated) = generateOnce(
                        promptText = prompt,
                        thinking = useThinking,
                        sampler = samplerConfig,
                        statusLabel = "回答生成中（$responseModeStatus）",
                        withImage = true
                    )
                    throwIfCancelled()

                    val translatedAnswer = if (translate) {
                        translateKeepingCode(activeTranslator!!, rawAnswer)
                    } else {
                        rawAnswer
                    }

                    // --- 2パス目: calc検算を本文に反映する ---
                    // 1パス目の本文は暗算で書かれていることがあり、検算結果と
                    // 食い違う（本文530本 vs 検算459本など）。calcがある場合は
                    // 検算済み変数を渡して本文だけ書き直させ、派生した数は
                    // {\変数名/} プレースホルダーで書かせてシステムが置換する。
                    val evaluation = evaluateCalcBlocks(translatedAnswer)
                    // 2パス目は条件付き。本文に置換できるプレースホルダーが
                    // 既にあれば置換だけで本文と検算が一致するので書き直さない。
                    val needsRewrite = evaluation.hasCalc &&
                        evaluation.variables.isNotEmpty() &&
                        evaluation.hasDerivedValue &&
                        !hasUsableCalcPlaceholder(evaluation.body, evaluation.variables)
                    val finalAnswer = if (needsRewrite) {
                        statusText = "検算結果を本文に反映中"
                        val variableLines = evaluation.variables.entries.joinToString("\n") {
                            "${it.key} = ${Calculator.format(it.value)}"
                        }
                        val rewritePrompt = buildString {
                            appendLine("Rewrite the draft answer below so it uses the verified calculation results. Keep the ENTIRE draft: every section, explanation, and step, in the same structure and about the same length. Do not summarize, shorten, or drop the reasoning; only fix the numbers (as placeholders) and any sentence that depended on a wrong number. Never output only the conclusion.")
                            appendLine("Answer in the same language as the QUESTION below, even if the draft is in another language. Output only the rewritten final answer, with no calc block and no explanation of the rewrite.")
                            appendLine("IMPORTANT: Never write a number that came from the calculation directly. Write the exact variable name from VERIFIED VARIABLES between double semicolons instead. For example, for final_amount write ;;final_amount;; (exact name only, do not add any prefix such as variable_). The app replaces placeholders with the verified values. Numbers given in the question may be written directly.")
                            appendLine()
                            appendLine("QUESTION:")
                            appendLine(userMessage)
                            appendLine()
                            appendLine("VERIFIED VARIABLES:")
                            appendLine(variableLines)
                            appendLine()
                            appendLine("DRAFT ANSWER:")
                            append(evaluation.body)
                        }
                        val rewritten = try {
                            generateOnce(
                                promptText = rewritePrompt,
                                thinking = false,
                                sampler = SamplerConfig(
                                    topK = topK,
                                    topP = topP.toDouble(),
                                    temperature = 0.2
                                ),
                                statusLabel = "検算結果を本文に反映中",
                                keepThought = rawThought
                            ).first
                        } catch (e: CancellationException) {
                            throw e
                        } catch (_: Exception) {
                            // 書き直しに失敗したら1パス目の本文をそのまま使う。
                            throwIfCancelled()
                            ""
                        }
                        throwIfCancelled()
                        // 書き直し側がcalcブロックを付けたら除去し、変数は統合する。
                        val rewriteEvaluation = evaluateCalcBlocks(rewritten)
                        val merged = if (rewriteEvaluation.variables.isEmpty()) {
                            evaluation
                        } else {
                            evaluation.copy(
                                variables = evaluation.variables + rewriteEvaluation.variables,
                                verifiedLines = evaluation.verifiedLines +
                                    rewriteEvaluation.verifiedLines
                            )
                        }
                        val rewrittenBody = rewriteEvaluation.body
                        // 書き直しが結論だけに縮んでしまったら捨てて、
                        // 1パス目の本文にプレースホルダー置換だけ適用する。
                        val useRewrite = rewrittenBody.isNotBlank() &&
                            rewrittenBody.length >= evaluation.body.length * 2 / 5
                        finalizeCalcAnswer(
                            if (useRewrite) rewrittenBody else evaluation.body,
                            merged
                        )
                    } else {
                        finalizeCalcAnswer(evaluation.body, evaluation)
                    }
                    Triple(finalAnswer, rawThought, wasTruncated)
                }
                // calc検算とプレースホルダー置換は生成側（2パス目）で済んでいる。
                val (replyText, thoughtText, wasTruncated) = reply
                runCatching { conversationMemoryManager.saveTurn(if (imagePath != null) "$userMessage [画像を添付した]" else userMessage, replyText) }
                messages[streamingIndex] =
                    ChatMessage(false, replyText, thoughtText, wasTruncated)
                statusText = "待機中"
            } catch (e: CancellationException) {
                // 中止: 途中までの回答を残し、メモリには保存しない。
                val kept = partialAnswer.ifBlank { "（中止しました）" }
                messages[streamingIndex] = ChatMessage(
                    false,
                    if (partialAnswer.isBlank()) kept else "$kept\n\n（中止しました）",
                    partialThought
                )
                statusText = "待機中"
            } catch (e: Exception) {
                if (cancelRequested.get()) {
                    // cancelProcess()が通常例外として返ってきた場合も中止扱い。
                    val kept = partialAnswer.ifBlank { "（中止しました）" }
                    messages[streamingIndex] = ChatMessage(
                        false,
                        if (partialAnswer.isBlank()) kept else "$kept\n\n（中止しました）",
                        partialThought
                    )
                    statusText = "待機中"
                } else {
                    messages[streamingIndex] =
                        ChatMessage(false, "エラー: ${e.javaClass.simpleName}:${e.message}")
                    statusText = "エラー発生"
                }
            } finally {
                isGenerating = false
                isBusy = false
            }
        }
        generationJob = job
        // ジョブ本体が実行される前にキャンセルされた場合でもUI状態を戻す。
        job.invokeOnCompletion {
            isGenerating = false
            isBusy = false
            synchronized(conversationLock) { activeConversation = null }
        }
    }

    fun stopGeneration() {
        if (!isGenerating && generationJob?.isActive != true) return
        cancelRequested.set(true)
        // ロード中（メモリ再構築中）の会話も止める。
        conversationMemoryManager.cancelActiveConversation()
        // Flowの収集を止めるだけではエンジン側の生成は止まらないので、
        // LiteRT-LMのcancelProcess()で生成自体を止める。
        // ただしclose開始後の会話には呼ばない（ネイティブ側の競合回避）。
        synchronized(conversationLock) {
            if (!conversationClosing.get()) {
                runCatching { activeConversation?.cancelProcess() }
            }
        }
        generationJob?.cancel()
    }

    // タブレットモード: 横幅600dp以上では本文を最大840dpに抑えて中央寄せし、
    // 余白を広げる。Questの大きなパネルやタブレットで間延びしないようにする。
    BoxWithConstraints(
        Modifier
            .fillMaxSize()
            .imePadding()
            // キーボード以外をタップしたらフォーカスを外してキーボードを閉じる。
            // これが無いと、持ち上がった画面がタップしても戻らない。
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null
            ) { focusManager.clearFocus() }
    ) {
        val isTablet = maxWidth >= 600.dp
        Column(
            Modifier
                .fillMaxSize()
                .widthIn(max = if (isTablet) 840.dp else Dp.Unspecified)
                .align(Alignment.Center)
                .padding(if (isTablet) 24.dp else 12.dp)
        ) {
        // 上部はカートリッジと歯車（設定）だけに絞る。
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically
        ) {
            FilledTonalButton(
                enabled = !isBusy,
                onClick = { showCartridgeDialog = true }
            ) {
                IconText(R.drawable.ic_sd_card, "カートリッジ (${activeCartridgeIds.size})")
            }
            Spacer(Modifier.weight(1f))
            IconButton(onClick = { showSettingsDialog = true }) {
                Icon(
                    painterResource(R.drawable.ic_settings),
                    contentDescription = "設定",
                    modifier = Modifier.size(24.dp)
                )
            }
        }
        if (isBusy || isGenerating) {
            Spacer(Modifier.height(4.dp))
            LinearProgressIndicator(Modifier.fillMaxWidth())
        }
        Spacer(Modifier.height(8.dp))

        if (engine == null) {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("PocketCartridge", style = MaterialTheme.typography.titleMedium)
                Text(statusText, style = MaterialTheme.typography.bodySmall)
                OutlinedButton(
                    modifier = Modifier.fillMaxWidth(),
                    enabled = !isBusy,
                    onClick = { mainModelPicker.launch(arrayOf("*/*")) }
                ) {
                    Text(if (hasModel(mainModelFile)) "Gemmaモデル選択済み" else "1. Gemmaモデルを選択")
                }
                OutlinedButton(
                    modifier = Modifier.fillMaxWidth(),
                    enabled = !isBusy,
                    onClick = { translatorPicker.launch(arrayOf("*/*")) }
                ) {
                    Text(if (hasModel(translatorModelFile)) "翻訳モデル選択済み" else "2. 翻訳モデル（任意）")
                }
                OutlinedButton(enabled = !isBusy, onClick = { showCartridgeDialog = true }) {
                    Text("カートリッジ管理 (${installedCartridges.size})")
                }
                if (hasModel(mainModelFile)) {
                    Button(enabled = !isBusy, onClick = {
                        scope.launch {
                            isBusy = true
                            loadMainModel()
                            isBusy = false
                        }
                    }) { Text("保存済みGemmaで起動") }
                }
            }
        } else {
            Box(Modifier.weight(1f).fillMaxWidth()) {
            LazyColumn(
                state = chatListState,
                modifier = Modifier.fillMaxSize(),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                itemsIndexed(messages) { messageIndex, message ->
                    if (message.isUser) {
                        // ユーザーは右寄せのコンパクトな吹き出し（内容幅、最大340dp）。
                        Column(modifier = Modifier.fillMaxWidth()) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.End
                            ) {
                                Surface(
                                    modifier = Modifier.widthIn(max = 340.dp),
                                    shape = RoundedCornerShape(
                                        topStart = 18.dp,
                                        topEnd = 18.dp,
                                        bottomStart = 18.dp,
                                        bottomEnd = 4.dp
                                    ),
                                    color = MaterialTheme.colorScheme.primaryContainer
                                ) {
                                    Column(
                                        modifier = Modifier.padding(
                                            start = 14.dp, end = 14.dp, top = 10.dp, bottom = 10.dp
                                        )
                                    ) {
                                        message.imagePath?.let { path ->
                                            AttachmentThumbnail(path, maxWidthDp = 260)
                                            Spacer(Modifier.height(6.dp))
                                        }
                                        SelectionContainer {
                                            Text(message.text)
                                        }
                                    }
                                }
                            }
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.End
                            ) {
                                TextButton(
                                    onClick = { clipboard.setText(AnnotatedString(message.text)) },
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                                    modifier = Modifier.heightIn(min = 40.dp)
                                ) { IconText(R.drawable.ic_content_copy, "コピー") }
                            }
                        }
                    } else Column {
                    Card(
                        colors = CardDefaults.cardColors(
                            containerColor = MaterialTheme.colorScheme.surfaceVariant
                        ),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(
                            modifier = Modifier.fillMaxWidth().padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Text("Gemma")
                            if (message.isStreaming && message.text.isEmpty()) {
                                TypingIndicator()
                            } else {
                                MarkdownText(message.text)
                                if (message.isStreaming) {
                                    TypingIndicator()
                                }
                            }

                            if (!message.isUser && message.wasTruncated) {
                                Text(
                                    "トークン上限に達したため、思考モードの回答が途中で終了しました。",
                                    color = MaterialTheme.colorScheme.error,
                                    style = MaterialTheme.typography.bodySmall
                                )
                            }

                            val thoughtText = message.thought
                            if (!message.isUser && !thoughtText.isNullOrBlank()) {
                                val isThoughtExpanded = expandedThoughts[messageIndex] == true
                                val thinkingBlock = buildString {
                                    append("<think>\n")
                                    append(thoughtText)
                                    if (!thoughtText.endsWith("\n")) append('\n')
                                    append("</think>")
                                }

                                if (isThoughtExpanded) {
                                    Surface(
                                        modifier = Modifier.fillMaxWidth(),
                                        color = MaterialTheme.colorScheme.surface,
                                        shape = MaterialTheme.shapes.small
                                    ) {
                                        SelectionContainer {
                                            Text(
                                                thinkingBlock,
                                                modifier = Modifier.padding(10.dp),
                                                style = MaterialTheme.typography.bodySmall
                                            )
                                        }
                                    }
                                }
                                // Thinking関連はカード内（表示エリアの近く）に置く。
                                // カード下の列はコピーと別の回答だけにすっきりさせる。
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.End,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    TextButton(
                                        onClick = {
                                            expandedThoughts[messageIndex] = !isThoughtExpanded
                                        },
                                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                                        modifier = Modifier.heightIn(min = 40.dp)
                                    ) {
                                        ButtonIcon(R.drawable.ic_psychology)
                                        Spacer(Modifier.width(6.dp))
                                        Text(
                                            if (isThoughtExpanded) "Thinkingを閉じる"
                                            else "Thinkingを表示"
                                        )
                                    }
                                    TextButton(
                                        onClick = {
                                            clipboard.setText(AnnotatedString(thinkingBlock))
                                        },
                                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                                        modifier = Modifier.heightIn(min = 40.dp)
                                    ) { IconText(R.drawable.ic_content_copy, "Thinkingをコピー") }
                                }
                            }
                        }
                    }
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.End,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        TextButton(
                            onClick = { clipboard.setText(AnnotatedString(message.text)) },
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                            modifier = Modifier.heightIn(min = 40.dp)
                        ) { IconText(R.drawable.ic_content_copy, "コピー") }
                        // 別の回答: 最後のGemma回答だけ、直前のユーザーメッセージで再生成する。
                        if (messageIndex == messages.lastIndex && !message.isStreaming) {
                            TextButton(
                                enabled = !isBusy && !isGenerating,
                                onClick = {
                                    val prevUserMessage = messages.getOrNull(messageIndex - 1)
                                        ?.takeIf { it.isUser }
                                    if (prevUserMessage != null) {
                                        messages[messageIndex] =
                                            ChatMessage(false, "", null, false, true)
                                        startGeneration(
                                            prevUserMessage.text,
                                            messageIndex,
                                            prevUserMessage.imagePath
                                        )
                                    }
                                },
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                                modifier = Modifier.heightIn(min = 40.dp)
                            ) { IconText(R.drawable.ic_refresh, "別の回答") }
                        }
                    }
                    }
                }
            }
            if (!followBottom && messages.isNotEmpty()) {
                FilledTonalButton(
                    onClick = {
                        followBottom = true
                        scope.launch {
                            isAutoScrolling = true
                            try {
                                chatListState.animateScrollToItem(messages.lastIndex, Int.MAX_VALUE)
                            } finally {
                                isAutoScrolling = false
                            }
                        }
                    },
                    modifier = Modifier.align(Alignment.BottomCenter).padding(bottom = 8.dp)
                ) { IconText(R.drawable.ic_arrow_downward, "最新へ") }
            }
            }
            pendingImagePath?.let { path ->
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.padding(top = 8.dp)
                ) {
                    AttachmentThumbnail(path, maxWidthDp = 72)
                    Spacer(Modifier.width(8.dp))
                    Text("画像を添付中", style = MaterialTheme.typography.bodySmall)
                    IconButton(onClick = { pendingImagePath = null }) {
                        Icon(
                            painterResource(R.drawable.ic_close),
                            contentDescription = "添付を取り消す",
                            modifier = Modifier.size(20.dp)
                        )
                    }
                }
            }
            // 入力欄は全幅にして、ボタン類は下の行に置く。横並びだと
            // Questのパネル幅では入力欄が細くなり、長文が縦長になってしまう。
            Column(modifier = Modifier.padding(top = 8.dp)) {
                OutlinedTextField(
                    value = inputText,
                    onValueChange = { inputText = it },
                    modifier = Modifier.fillMaxWidth(),
                    // 3行を超えたら入力欄の中でスクロールする。
                    maxLines = 3,
                    placeholder = { Text("メッセージを入力...") }
                    // 生成中でも入力できる（送信は完了/中止後）。
                )
                Spacer(Modifier.height(4.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                // 応答モードのプルアップ（高速/思考）。
                FilledTonalButton(
                    enabled = !isBusy,
                    onClick = { showModeSheet = true },
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp)
                ) {
                    ButtonIcon(
                        if (responseMode == ResponseMode.THINKING) R.drawable.ic_psychology
                        else R.drawable.ic_bolt
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(if (responseMode == ResponseMode.THINKING) "思考" else "高速")
                    ButtonIcon(R.drawable.ic_keyboard_arrow_up)
                }
                Spacer(Modifier.width(4.dp))
                IconButton(
                    enabled = !isBusy && visionAvailable,
                    onClick = { imagePicker.launch(arrayOf("image/*")) }
                ) {
                    Icon(
                        painterResource(R.drawable.ic_image),
                        contentDescription = "画像を添付",
                        modifier = Modifier.size(24.dp)
                    )
                }
                Spacer(Modifier.weight(1f))
                if (isGenerating) {
                    // Gemmaのターン中は送信ボタンが中止ボタンになる。
                    Button(onClick = { stopGeneration() }) { IconText(R.drawable.ic_stop, "中止") }
                } else {
                    Button(
                        enabled = !isBusy && (inputText.isNotBlank() || pendingImagePath != null),
                        onClick = {
                            val imagePath = pendingImagePath
                            val userMessage = inputText.ifBlank {
                                "この画像について説明してください"
                            }
                            inputText = ""
                            pendingImagePath = null
                            focusManager.clearFocus()
                            messages.add(
                                ChatMessage(true, userMessage, imagePath = imagePath)
                            )
                            val streamingIndex = messages.size
                            messages.add(ChatMessage(false, "", null, false, true))
                            startGeneration(userMessage, streamingIndex, imagePath)
                        }
                     ) {
                        Icon(
                            painterResource(R.drawable.ic_arrow_upward),
                            contentDescription = "送信",
                            modifier = Modifier.size(20.dp)
                        )
                    }
                }
                }
            }
        }
        }
    }
}


/**
 * Reads Message.finishReason when the installed LiteRT-LM version exposes it.
 * Reflection keeps this source compatible with versions whose Message class
 * does not yet declare the finishReason property.
 */
private fun readFinishReasonCompat(message: Any): String? {
    return try {
        val getter = message.javaClass.methods.firstOrNull {
            it.name == "getFinishReason" && it.parameterCount == 0
        } ?: return null
        getter.invoke(message)?.toString()
    } catch (_: ReflectiveOperationException) {
        null
    } catch (_: SecurityException) {
        null
    }
}

private fun translateKeepingCode(translator: LiteRtTranslator, text: String): String {
    val fence = "```"
    return text.split(fence).mapIndexed { index, part ->
        if (index % 2 == 1) fence + part + fence
        else if (part.isBlank()) part else translator.toJapanese(part)
    }.joinToString("")
}

/**
 * calcブロックを評価した結果。
 * body: calcブロックを除いた本文（{\変数名/} プレースホルダー入り）
 * variables: 検算済み変数、verifiedLines: 検算セクション表示用
 */
private data class CalcEvaluation(
    val body: String,
    val variables: Map<String, Double>,
    val verifiedLines: List<String>,
    val hasCalc: Boolean,
    // 演算を含む文があるか。g = 1 のような定数代入だけなら本文の
    // 書き直し（2パス目）も検算表示も不要で、生成時間を倍にしない。
    val hasDerivedValue: Boolean = false
)

private val calcBlockRegex = Regex("```calc\\s*\\n(.*?)```", RegexOption.DOT_MATCHES_ALL)
// プレースホルダーは ;;変数名;; 形式。旧形式 {\変数名/} も取りこぼし対策で置換する。
private val calcPlaceholderRegex = Regex("""[;；]{2}\s*([A-Za-z_][A-Za-z0-9_]*)\s*[;；]{2}|\{\\([A-Za-z_][A-Za-z0-9_]*)/\}""")

/** Finds ```calc blocks in the model reply and evaluates them with [Calculator]. */
private fun evaluateCalcBlocks(text: String): CalcEvaluation {
    val blocks = calcBlockRegex.findAll(text).toList()
    val body = stripLatex(calcBlockRegex.replace(text, ""))
        .replace(Regex("\n{3,}"), "\n\n")
        .trim()
    if (blocks.isEmpty()) return CalcEvaluation(body, emptyMap(), emptyList(), false)
    val verified = mutableListOf<String>()
    // calcが複数ブロックに分かれていても変数を引き継げるよう共有する。
    val calcVariables = mutableMapOf<String, Double>()
    var hasStatement = false
    var hasDerivedValue = false
    var hasCalcError = false
    for (block in blocks) {
        // コメントと空行だけのcalcブロックは検算対象にしない。
        val blockHasStatement = block.groupValues[1].lines().any { line ->
            val trimmed = line.trim()
            trimmed.isNotEmpty() && !trimmed.startsWith("#")
        }
        if (!blockHasStatement) continue
        hasStatement = true
        if (block.groupValues[1].lines().any { isDerivedCalcStatement(it) }) {
            hasDerivedValue = true
        }
        try {
            verified.addAll(Calculator.evaluateBlock(block.groupValues[1], calcVariables))
        } catch (e: Calculator.CalcException) {
            hasCalcError = true
            verified.add("計算エラー: ${e.message}")
        } catch (e: StackOverflowError) {
            hasCalcError = true
            // 異常に深い式でもアプリを落とさない。
            verified.add("計算エラー: 式が深すぎます")
        }
    }
    // 定数代入だけのcalc（g = 1 など）は検算表示も出さない。
    val shownVerified = if (hasDerivedValue || hasCalcError) verified else emptyList()
    return CalcEvaluation(body, calcVariables.toMap(), shownVerified, hasStatement, hasDerivedValue)
}

/**
 * calcの1文が演算を含むか。数値リテラルや変数のコピーだけ
 * （g = 1、final_number = g）は演算なしとみなす。
 */
private fun isDerivedCalcStatement(line: String): Boolean {
    val statement = line.substringBefore('#').trim()
    if (statement.isEmpty()) return false
    val rhs = statement.substringAfter('=', statement).trim()
        .removeSurrounding("(", ")").trim()
    if (rhs.matches(Regex("""[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?"""))) return false
    if (rhs.matches(Regex("""[A-Za-z_][A-Za-z0-9_]*""")) &&
        rhs !in setOf("pi", "e", "tau")
    ) return false
    return true
}

/** 本文に、検算済み変数へ置換できるプレースホルダーがあるか。 */
private fun hasUsableCalcPlaceholder(body: String, variables: Map<String, Double>): Boolean {
    if (variables.isEmpty()) return false
    return calcPlaceholderRegex.findAll(body).any { match ->
        val name = match.groupValues[1].ifEmpty { match.groupValues[2] }
        val stripped = if (name.startsWith("variable_", ignoreCase = true)) {
            name.substring("variable_".length)
        } else name
        variables.containsKey(name) || variables.containsKey(stripped) ||
            variables.keys.any { it.equals(stripped, ignoreCase = true) }
    }
}

/** ;;変数名;; プレースホルダーを検算済みの値に置換する。未知の名前はそのまま残す。 */
private fun substituteCalcPlaceholders(text: String, variables: Map<String, Double>): String {
    if (variables.isEmpty()) return text
    return calcPlaceholderRegex.replace(text) { match ->
        val name = match.groupValues[1].ifEmpty { match.groupValues[2] }
        // モデルが {\variable_water_in/} のように variable_ を前置して
        // しまうことがあるので、その場合は剥がして引き直す。
        val stripped = if (name.startsWith("variable_", ignoreCase = true)) {
            name.substring("variable_".length)
        } else name
        val value = variables[name]
            ?: variables[stripped]
            ?: variables.entries.singleOrNull {
                it.key.equals(stripped, ignoreCase = true)
            }?.value
        if (value != null) Calculator.format(value) else match.value
    }
}

/**
 * 本文（プレースホルダー入り）を最終表示にする。
 * プレースホルダーを検算値に置換し、検算セクションを末尾に付ける。
 */
private fun finalizeCalcAnswer(body: String, evaluation: CalcEvaluation): String {
    val substituted = substituteCalcPlaceholders(body, evaluation.variables)
    if (evaluation.verifiedLines.isEmpty()) return substituted
    val verification = "---\n**計算機による検算**\n```\n" +
        evaluation.verifiedLines.joinToString("\n") + "\n```"
    return if (substituted.isEmpty()) verification else substituted + "\n\n" + verification
}

/**
 * モデルが書きがちなLaTeX記法（$...$、\text{km}、\times、\lceil など）を
 * 素のテキストに寄せて読みやすくする。
 */
private fun stripLatex(text: String): String {
    var result = text
    result = result.replace(Regex("""\\text\{([^}]*)\}"""), "$1")
    result = result.replace(Regex("""\\mathrm\{([^}]*)\}"""), "$1")
    result = result.replace("\\times", "×")
    result = result.replace("\\div", "÷")
    result = result.replace("\\approx", "≈")
    result = result.replace("\\lceil", "⌈")
    result = result.replace("\\rceil", "⌉")
    result = result.replace("\\lfloor", "⌊")
    result = result.replace("\\rfloor", "⌋")
    result = result.replace(Regex("""\\frac\{([^}]*)\}\{([^}]*)\}"""), "($1/$2)")
    result = result.replace("$", "")
    return result
}

/**
 * 生成中であることを示すドットアニメーション（タイピングインジケータ）。
 */
/** 添付画像のサムネイル。大きなスクショでもメモリを食わないよう縮小して読む。 */
@Composable
private fun AttachmentThumbnail(path: String, maxWidthDp: Int) {
    val bitmap = remember(path) { decodeThumbnail(path) }
    if (bitmap != null) {
        Image(
            bitmap = bitmap.asImageBitmap(),
            contentDescription = "添付画像",
            contentScale = ContentScale.FillWidth,
            modifier = Modifier
                .widthIn(max = maxWidthDp.dp)
                .clip(RoundedCornerShape(10.dp))
        )
    } else {
        Text("[画像]", style = MaterialTheme.typography.bodySmall)
    }
}

private fun decodeThumbnail(path: String, maxDim: Int = 640): Bitmap? {
    return try {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        var sample = 1
        while (bounds.outWidth / (sample * 2) >= maxDim ||
            bounds.outHeight / (sample * 2) >= maxDim
        ) {
            sample *= 2
        }
        BitmapFactory.decodeFile(
            path,
            BitmapFactory.Options().apply { inSampleSize = sample }
        )
    } catch (_: Exception) {
        null
    }
}

/**
 * Material Symbolsのベクターアイコン（res/drawable/ic_*.xml）。
 * Material Iconsの依存（extendedは約35MB）を入れずに標準アイコンを使うため、
 * 必要な分だけを同梱している。色はボタンのcontent colorに追従する。
 */
@Composable
private fun ButtonIcon(@DrawableRes resId: Int) {
    Icon(
        painterResource(resId),
        contentDescription = null,
        modifier = Modifier.size(18.dp)
    )
}

/** アイコン+小ラベル。アイコンだけだと意味が伝わりにくい操作に使う。 */
@Composable
private fun IconText(@DrawableRes resId: Int, text: String) {
    ButtonIcon(resId)
    Spacer(Modifier.width(6.dp))
    Text(text)
}

@Composable
private fun TypingIndicator() {
    val transition = rememberInfiniteTransition(label = "typing")
    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(4.dp),
        modifier = Modifier.padding(vertical = 4.dp)
    ) {
        repeat(3) { index ->
            val progress by transition.animateFloat(
                initialValue = 0f,
                targetValue = 1f,
                animationSpec = infiniteRepeatable(
                    animation = tween(durationMillis = 600, delayMillis = index * 150),
                    repeatMode = RepeatMode.Reverse
                ),
                label = "typingDot$index"
            )
            Box(
                modifier = Modifier
                    .size(8.dp)
                    .graphicsLayer { translationY = -6f * progress }
                    .alpha(0.35f + 0.65f * progress)
                    .background(MaterialTheme.colorScheme.primary, CircleShape)
            )
        }
        Spacer(Modifier.width(4.dp))
        Text("生成中", style = MaterialTheme.typography.bodySmall)
    }
}


// 設定ダイアログの折りたたみ可能なセクション見出し。
@Composable
private fun SettingsSectionHeader(
    title: String,
    expanded: Boolean,
    onToggle: () -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable { onToggle() }
            .padding(vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            title,
            style = MaterialTheme.typography.titleSmall,
            modifier = Modifier.weight(1f)
        )
        Icon(
            painter = painterResource(
                if (expanded) R.drawable.ic_keyboard_arrow_up
                else R.drawable.ic_keyboard_arrow_down
            ),
            contentDescription = if (expanded) "$title を閉じる" else "$title を開く"
        )
    }
}

// 著作権表示ダイアログの1項目。
@Composable
private fun LicenseEntry(name: String, license: String, copyright: String) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(name, style = MaterialTheme.typography.titleSmall)
        Text(license, style = MaterialTheme.typography.bodySmall)
        Text(copyright, style = MaterialTheme.typography.bodySmall)
    }
}
