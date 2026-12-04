package com.pocketcartridge

import android.content.Context
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

data class ChatMessage(val isUser: Boolean, val text: String)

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
    val scope = rememberCoroutineScope()
    val mainModelFile = remember { File(context.filesDir, "gemma-4-E2B-it.litertlm") }
    val translatorModelFile = remember { File(context.filesDir, "translator.litertlm") }
    val cartridgeManager = remember { CartridgeManager(context) }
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
    var isBusy by remember { mutableStateOf(false) }
    var filesChanged by remember { mutableIntStateOf(0) }
    var useTranslation by remember { mutableStateOf(false) }
    var showCartridgeDialog by remember { mutableStateOf(false) }
    val messages = remember { mutableStateListOf<ChatMessage>() }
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
        statusText = "翻訳モデル準備完了（最大トークン: \$requestedMaxNumTokens）"
    }

    suspend fun loadMainModel(requestedMaxNumTokens: Int = maxNumTokens): Boolean {
        if (!hasModel(mainModelFile)) {
            statusText = "Gemmaモデルが未選択です"
            return false
        }
        return try {
            statusText = "Gemmaモデルを読み込み中..."
            val newEngine = withContext(Dispatchers.IO) {
                val candidate = Engine(
                    EngineConfig(
                        modelPath = mainModelFile.absolutePath,
                        backend = Backend.CPU(),
                        maxNumTokens = requestedMaxNumTokens
                    )
                )
                try {
                    candidate.initialize()
                    candidate
                } catch (error: Exception) {
                    candidate.close()
                    throw error
                }
            }
            val previousEngine = engine
            engine = newEngine
            previousEngine?.close()
            statusText = "Gemma準備完了（最大トークン: $requestedMaxNumTokens）${if (translator != null) "（翻訳モデル利用可）" else ""}"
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
                cartridgeFeedback = "${result.fileCount}ファイルから${result.chunkCount}チャンクを作成しました。カートリッジへ追加中..."
                val installed = withContext(Dispatchers.IO) {
                    result.pcartFile.inputStream().use { cartridgeManager.install(it) }
                }
                when (installed) {
                    is CartridgeResult.Success -> {
                        refreshCartridges(installed.cartridge.manifest.cartridgeId)
                        val count = installedCartridges.size
                        cartridgeFeedback = "追加しました: ${installed.cartridge.manifest.name}（${result.fileCount}ファイル／${result.chunkCount}チャンク、合計${count}個）"
                        statusText = "カートリッジ作成・追加完了"
                    }
                    is CartridgeResult.Failure -> {
                        cartridgeFeedback = "追加できませんでした: \${installed.message}"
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
                        cartridgeFeedback = "追加できませんでした: \${result.message}"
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
                            maxTokensError = "$MIN_MAX_NUM_TOKENS ～ $MIN_MAX_NUM_TOKENS の整数を入力してください。"
                        } else {
                            scope.launch {
                                isBusy = true
                                try {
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
                                            statusText = "最大トークン数を \$requested に設定しました。"
                                        } else {
                                            statusText = "最大トークン数を保存しました。翻訳モデルは再読み込みできませんでした: \${translatorReloadError.message}"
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
            title = { Text("知識カートリッジ (${activeCartridgeIds.size}/${installedCartridges.size})") },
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
                                Row(
                                    modifier = Modifier.fillMaxWidth().clickable {
                                        if (selected) activeCartridgeIds.remove(id) else activeCartridgeIds.add(id)
                                    }.padding(vertical = 4.dp),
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
                                    TextButton(enabled = !isBusy, onClick = {
                                        cartridgeManager.delete(id)
                                        activeCartridgeIds.remove(id)
                                        refreshCartridges()
                                    }) { Text("削除") }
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

    Column(Modifier.fillMaxSize().padding(12.dp)) {
        Column(
            modifier = Modifier.fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(Modifier.weight(1f)) {
                    Text("SkillDock", style = MaterialTheme.typography.titleMedium)
                    Text(statusText, style = MaterialTheme.typography.bodySmall, maxLines = 1)
                }
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.End,
                verticalAlignment = Alignment.CenterVertically
            ) {
                TextButton(
                    enabled = !isBusy,
                    onClick = {
                        maxTokensInput = maxNumTokens.toString()
                        maxTokensError = ""
                        showMaxTokensDialog = true
                    },
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp)
                ) {
                    Text("上限 \$maxNumTokens", style = MaterialTheme.typography.bodySmall)
                }
                if (translator != null) {
                    Spacer(Modifier.width(4.dp))
                    FilterChip(
                        selected = useTranslation,
                        onClick = { useTranslation = !useTranslation },
                        label = {
                            Text(
                                if (useTranslation) "翻訳ON" else "翻訳OFF",
                                style = MaterialTheme.typography.bodySmall
                            )
                        }
                    )
                }
                    .width(4.dp))
                FilledTonalButton(
                    enabled = !isBusy,
                    onClick = { showCartridgeDialog = true },
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp)
                ) {
                    Text("カートリッジ (\${activeCartridgeIds.size})", style = MaterialTheme.typography.bodySmall)
                }
            }
        }
        if (isBusy) {
            Spacer(Modifier.height(4.dp))
            LinearProgressIndicator(Modifier.fillMaxWidth())
        }
        Spacer(Modifier.height(8.dp))

        if (engine == null) {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(enabled = !isBusy, onClick = { mainModelPicker.launch(arrayOf("*/*")) }) {
                        Text(if (hasModel(mainModelFile)) "Gemmaモデル選択済み" else "1. Gemmaモデルを選択")
                    }
                    OutlinedButton(enabled = !isBusy, onClick = { translatorPicker.launch(arrayOf("*/*")) }) {
                        Text(if (hasModel(translatorModelFile)) "翻訳モデル選択済み" else "2. 翻訳モデル（任意）")
                    }
                }
                OutlinedButton(enabled = !isBusy, onClick = { showCartridgeDialog = true }) {
                    Text("カートリッジ管理 (\${installedCartridges.size})")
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
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.End
            ) {
                TextButton(
                    enabled = !isBusy,
                    onClick = { translatorPicker.launch(arrayOf("*/*")) }
                ) {
                    Text(if (translator == null) "翻訳モデルを追加" else "翻訳モデルを変更")
                }
            }
            LazyColumn(
                modifier = Modifier.weight(1f).fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(messages) { message ->
                    Card(
                        colors = CardDefaults.cardColors(
                            containerColor = if (message.isUser) MaterialTheme.colorScheme.primaryContainer
                            else MaterialTheme.colorScheme.surfaceVariant
                        ),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(Modifier.padding(10.dp)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(if (message.isUser) "あなた" else "Gemma", modifier = Modifier.weight(1f))
                                TextButton(onClick = { clipboard.setText(AnnotatedString(message.text)) }) { Text("コピー") }
                            }
                            SelectionContainer { Text(message.text) }
                        }
                    }
                }
            }
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp)) {
                OutlinedTextField(
                    value = inputText,
                    onValueChange = { inputText = it },
                    modifier = Modifier.weight(1f),
                    placeholder = { Text("メッセージを入力...") },
                    enabled = !isBusy
                )
                Spacer(Modifier.width(8.dp))
                Button(
                    enabled = !isBusy && inputText.isNotBlank(),
                    onClick = {
                        val userMessage = inputText
                        inputText = ""
                        messages.add(ChatMessage(true, userMessage))
                        val activeCarts = installedCartridges.filter { it.manifest.cartridgeId in activeCartridgeIds }
                        val translate = useTranslation && translator != null
                        val activeTranslator = translator
                        val activeEngine = engine
                        if (activeEngine == null) return@Button

                        scope.launch {
                            isBusy = true
                            try {
                                val reply = withContext(Dispatchers.IO) {
                                    val retrievalPlanner = CartridgeRetrievalPlanner(activeEngine, cartridgeManager)
                                    val plans = retrievalPlanner.createPlans(userMessage, activeCarts)

                                    val promptSections = activeCarts.mapNotNull { cartridge ->
                                        val plan = plans[cartridge.manifest.cartridgeId]
                                            ?: RetrievalPlan(RetrievalMode.NONE)

                                        val knowledgeEntries = when (plan.mode) {
                                            RetrievalMode.SEARCH ->
                                                cartridgeManager.searchKnowledge(
                                                    cartridge,
                                                    plan.query.ifBlank { userMessage },
                                                )

                                            RetrievalMode.ALL ->
                                                cartridgeManager.getAllKnowledge(cartridge)

                                            RetrievalMode.NONE ->
                                                emptyList()
                                        }

                                        if (knowledgeEntries.isEmpty()) {
                                            null
                                        } else {
                                            cartridgeManager.buildPrompt(
                                                cartridge,
                                                userMessage,
                                                knowledgeEntries,
                                            )
                                        }
                                    }

                                    var prompt = if (promptSections.isEmpty()) {
                                        userMessage
                                    } else {
                                        promptSections.joinToString("\n\n")
                                    }

                                    if (translate && activeTranslator != null) {
                                        prompt = activeTranslator.toEnglish(prompt)
                                    }

                                    val conversation = activeEngine.createConversation()
                                    val response = try {
                                        conversation.sendMessage(prompt).toString()
                                    } finally {
                                        conversation.close()
                                    }

                                    if (translate && activeTranslator != null) {
                                        translateKeepingCode(activeTranslator, response)
                                    } else {
                                        response
                                    }
                                }
                                messages.add(ChatMessage(false, reply))
                                statusText = "待機中"
                            } catch (e: Exception) {
                                messages.add(ChatMessage(false, "エラー: ${e.javaClass.simpleName}:${e.message}"))
                                statusText = "エラー発生"
                            } finally {
                                isBusy = false
                            }
                        }
                    }
                ) { Text("送信") }
            }
        }
    }
}

private fun translateKeepingCode(translator: LiteRtTranslator, text: String): String {
    val fence = "```"
    return text.split(fence).mapIndexed { index, part ->
        if (index % 2 == 1) fence + part + fence
        else if (part.isBlank()) part else translator.toJapanese(part)
    }.joinToString("")
}
