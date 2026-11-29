package com.pocketcartridge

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
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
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

    // メインモデルと翻訳専用モデルを単体ファイルとして管理
    val internalModelFile = remember { File(context.filesDir, "gemma-4-E2B-it.litertlm") }
    val internalTranslatorFile = remember { File(context.filesDir, "translator.litertlm") }
    val cartridgeManager = remember { CartridgeManager(context) }

    var engine by remember { mutableStateOf<Engine?>(null) }
    var translator by remember { mutableStateOf<LiteRtTranslator?>(null) }
    var statusText by remember { mutableStateOf("未起動：Gemmaモデル（＋任意で翻訳モデル・カートリッジ）を選択してください") }
    var inputText by remember { mutableStateOf("") }
    var isBusy by remember { mutableStateOf(false) }
    var readyTrigger by remember { mutableIntStateOf(0) }
    var useTranslation by remember { mutableStateOf(false) }
    var showCartridgeDialog by remember { mutableStateOf(false) }

    val messages = remember { mutableStateListOf<ChatMessage>() }
    val installedCartridges = remember { mutableStateListOf<Cartridge>() }
    val activeCartridgeIds = remember { mutableStateListOf<String>() }

    fun refreshCartridges(autoSelectNewId: String? = null) {
        val ids = cartridgeManager.installedIds()
        val loaded = mutableListOf<Cartridge>()
        for (id in ids) {
            val res = cartridgeManager.loadInstalled(id)
            if (res is CartridgeResult.Success) {
                loaded.add(res.cartridge)
            }
        }
        installedCartridges.clear()
        installedCartridges.addAll(loaded)
        activeCartridgeIds.retainAll(loaded.map { it.manifest.cartridgeId }.toSet())
        if (autoSelectNewId != null && !activeCartridgeIds.contains(autoSelectNewId)) {
            activeCartridgeIds.add(autoSelectNewId)
        }
    }

    LaunchedEffect(Unit) {
        refreshCartridges()
    }

    DisposableEffect(Unit) {
        onDispose {
            engine?.close()
            translator?.close()
        }
    }

    fun isTranslatorReady(): Boolean {
        @Suppress("UNUSED_EXPRESSION")
        readyTrigger
        return internalTranslatorFile.exists() && internalTranslatorFile.length() > 0L
    }

    fun isGemmaReady(): Boolean {
        @Suppress("UNUSED_EXPRESSION")
        readyTrigger
        return internalModelFile.exists() && internalModelFile.length() > 0L
    }

    // 翻訳専用 LiteRT-LM Engine の初期化
    suspend fun initTranslatorOnly() {
        if (!isTranslatorReady()) return
        try {
            statusText = "翻訳用 LiteRT-LM エンジンを読み込み中..."
            translator?.close()
            translator = withContext(Dispatchers.IO) {
                LiteRtTranslator(internalTranslatorFile)
            }
            useTranslation = true
            statusText = if (engine != null) {
                "待機中（メイン＋翻訳エンジン準備完了）"
            } else {
                "翻訳エンジン準備完了（メインモデルを選択してください）"
            }
        } catch (e: Exception) {
            translator = null
            useTranslation = false
            statusText = "翻訳エンジン初期化エラー: ${e.javaClass.simpleName}:${e.message}"
        }
    }

    // メイン推論用 LiteRT-LM Engine の初期化
    suspend fun initAll() {
        if (!isGemmaReady()) {
            statusText = "Gemma 4 モデルが未選択です"
            return
        }
        if (isTranslatorReady() && translator == null) {
            initTranslatorOnly()
        }

        try {
            statusText = "Gemma 4 E2B 起動中（数秒かかります）..."
            engine?.close()
            engine = withContext(Dispatchers.IO) {
                Engine(
                    EngineConfig(
                        modelPath = internalModelFile.absolutePath,
                        backend = Backend.CPU(),
                        maxNumTokens = 2048
                    )
                ).apply { initialize() }
            }
            statusText = if (translator != null) {
                "待機中（Gemma 4 E2B ＋ 翻訳エンジン 準備完了）"
            } else {
                "待機中（Gemma 4 E2B 準備完了）"
            }
        } catch (e: Exception) {
            statusText = "Gemma初期化エラー: ${e.javaClass.simpleName}:${e.message}"
        }
    }

    // 1. フォルダを選択して .pcart を作成＆即インストール
    val folderPackPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            isBusy = true
            try {
                statusText = "フォルダからカートリッジを生成中..."
                val packResult = withContext(Dispatchers.IO) {
                    CartridgePacker.packFromTreeUri(context, uri)
                }
                statusText = "カートリッジをインストール中..."
                val installResult = withContext(Dispatchers.IO) {
                    packResult.pcartFile.inputStream().use { cartridgeManager.install(it) }
                }
                when (installResult) {
                    is CartridgeResult.Success -> {
                        val newId = installResult.cartridge.manifest.cartridgeId
                        refreshCartridges(autoSelectNewId = newId)
                        statusText = "作成＆追加完了: ${installResult.cartridge.manifest.name} (${packResult.fileCount}件)"
                    }
                    is CartridgeResult.Failure -> {
                        statusText = "インストール失敗: ${installResult.message}"
                    }
                }
            } catch (e: Exception) {
                statusText = "カートリッジ作成エラー: ${e.message}"
            } finally {
                isBusy = false
            }
        }
    }

    // 2. 既存の .pcart ファイルを複数同時インポート
    val pcartMultiPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris: List<Uri> ->
        if (uris.isEmpty()) return@rememberLauncherForActivityResult
        scope.launch {
            isBusy = true
            var successCount = 0
            var lastId: String? = null
            var lastError: String? = null
            try {
                withContext(Dispatchers.IO) {
                    for (uri in uris) {
                        context.contentResolver.openInputStream(uri)?.use { input ->
                            when (val res = cartridgeManager.install(input)) {
                                is CartridgeResult.Success -> {
                                    successCount++
                                    lastId = res.cartridge.manifest.cartridgeId
                                }
                                is CartridgeResult.Failure -> {
                                    lastError = res.message
                                }
                            }
                        }
                    }
                }
                refreshCartridges(autoSelectNewId = lastId)
                statusText = if (successCount > 0) {
                    "${successCount}個のカートリッジを追加しました"
                } else {
                    "追加失敗: ${lastError ?: "不明なエラー"}"
                }
            } catch (e: Exception) {
                statusText = "読込エラー: ${e.message}"
            } finally {
                isBusy = false
            }
        }
    }

    // メインの .litertlm ファイル選択
    val gemmaPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            isBusy = true
            try {
                statusText = "Gemma 4 モデルをコピー中..."
                withContext(Dispatchers.IO) {
                    context.contentResolver.openInputStream(uri)?.use { input ->
                        FileOutputStream(internalModelFile).use { output -> input.copyTo(output, 1024 * 1024) }
                    }
                }
                readyTrigger++
                statusText = "Gemma 4 モデル保存完了"
                initAll()
            } catch (e: Exception) {
                if (internalModelFile.exists()) internalModelFile.delete()
                readyTrigger++
                statusText = "Gemma読込エラー: ${e.javaClass.simpleName}:${e.message}"
            } finally {
                isBusy = false
            }
        }
    }

    // 翻訳専用の .litertlm ファイル選択（単体ロード）
    val translatorModelPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            isBusy = true
            try {
                statusText = "翻訳用 .litertlm モデルをコピー中..."
                withContext(Dispatchers.IO) {
                    context.contentResolver.openInputStream(uri)?.use { input ->
                        FileOutputStream(internalTranslatorFile).use { output -> input.copyTo(output, 1024 * 1024) }
                    }
                }
                readyTrigger++
                initTranslatorOnly()
            } catch (e: Exception) {
                if (internalTranslatorFile.exists()) internalTranslatorFile.delete()
                readyTrigger++
                statusText = "翻訳モデル読込エラー: ${e.javaClass.simpleName}:${e.message}"
            } finally {
                isBusy = false
            }
        }
    }

    if (showCartridgeDialog) {
        AlertDialog(
            onDismissRequest = { if (!isBusy) showCartridgeDialog = false },
            title = { Text("知識カートリッジ管理 (${activeCartridgeIds.size}/${installedCartridges.size} 有効)") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            enabled = !isBusy,
                            onClick = { folderPackPicker.launch(null) },
                            modifier = Modifier.weight(1f)
                        ) { Text("📁 フォルダから作成") }
                        OutlinedButton(
                            enabled = !isBusy,
                            onClick = { pcartMultiPicker.launch(arrayOf("/")) },
                            modifier = Modifier.weight(1f)
                        ) { Text("📥 .pcart複数追加") }
                    }
                    HorizontalDivider()
                    if (installedCartridges.isEmpty()) {
                        Text(
                            "カートリッジがまだありません。上のボタンからフォルダを選ぶか .pcart を追加してください。",
                            style = MaterialTheme.typography.bodySmall
                        )
                    } else {
                        LazyColumn(modifier = Modifier.heightIn(max = 260.dp)) {
                            items(installedCartridges, key = { it.manifest.cartridgeId }) { cart ->
                                val id = cart.manifest.cartridgeId
                                val checked = activeCartridgeIds.contains(id)
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clickable {
                                            if (checked) activeCartridgeIds.remove(id) else activeCartridgeIds.add(id)
                                        }
                                        .padding(vertical = 4.dp)
                                ) {
                                    Checkbox(
                                        checked = checked,
                                        onCheckedChange = { isChecked ->
                                            if (isChecked) {
                                                if (!activeCartridgeIds.contains(id)) activeCartridgeIds.add(id)
                                            } else {
                                                activeCartridgeIds.remove(id)
                                            }
                                        }
                                    )
                                    Column(modifier = Modifier.weight(1f)) {
                                        Text(cart.manifest.name, style = MaterialTheme.typography.bodyMedium)
                                        Text(id, style = MaterialTheme.typography.labelSmall)
                                    }
                                    TextButton(
                                        enabled = !isBusy,
                                        onClick = {
                                            cartridgeManager.delete(id)
                                            refreshCartridges()
                                        }
                                    ) { Text("削除", color = MaterialTheme.colorScheme.error) }
                                }
                            }
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(enabled = !isBusy, onClick = { showCartridgeDialog = false }) { Text("閉じる") }
            }
        )
    }

    Column(modifier = Modifier.fillMaxSize().padding(12.dp)) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text("PocketCartridgeAI1", style = MaterialTheme.typography.titleMedium)
                Text(statusText, style = MaterialTheme.typography.bodySmall)
            }
            if (translator != null) {
                FilterChip(
                    selected = useTranslation,
                    onClick = { useTranslation = !useTranslation },
                    label = { Text(if (useTranslation) "日英翻訳ON" else "日本語直結") }
                )
                Spacer(Modifier.width(6.dp))
            }
            FilledTonalButton(
                enabled = !isBusy,
                onClick = { showCartridgeDialog = true }
            ) {
                Text("📦 カートリッジ (${activeCartridgeIds.size})")
            }
        }
        if (isBusy) {
            Spacer(Modifier.height(4.dp))
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
        }
        Spacer(Modifier.height(8.dp))
        if (engine == null) {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(enabled = !isBusy, onClick = { gemmaPicker.launch(arrayOf("/")) }) {
                        Text(if (isGemmaReady()) "Gemmaモデル (済)" else "1. Gemmaモデル (.litertlm)")
                    }
                    OutlinedButton(enabled = !isBusy, onClick = { translatorModelPicker.launch(arrayOf("/")) }) {
                        Text(if (isTranslatorReady()) "翻訳モデル (済)" else "2. 翻訳モデル (.litertlm・任意)")
                    }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(enabled = !isBusy, onClick = { showCartridgeDialog = true }) {
                        Text("3. カートリッジ事前準備 (${installedCartridges.size}個保存済)")
                    }
                    if (isGemmaReady()) {
                        Button(
                            enabled = !isBusy,
                            onClick = {
                                scope.launch {
                                    isBusy = true
                                    initAll()
                                    isBusy = false
                                }
                            }
                        ) { Text("保存済みモデルで起動") }
                    }
                }
            }
        } else {
            LazyColumn(
                modifier = Modifier.weight(1f).fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(messages) { msg ->
                    Card(
                        colors = CardDefaults.cardColors(
                            containerColor = if (msg.isUser) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant
                        ),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(Modifier.padding(10.dp)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(
                                    if (msg.isUser) "あなた" else "Gemma 4",
                                    style = MaterialTheme.typography.labelMedium,
                                    modifier = Modifier.weight(1f)
                                )
                                TextButton(onClick = { clipboard.setText(AnnotatedString(msg.text)) }) { Text("コピー") }
                            }
                            SelectionContainer { Text(msg.text) }
                        }
                    }
                }
            }
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp)) {
                OutlinedTextField(
                    value = inputText,
                    onValueChange = { inputText = it },
                    modifier = Modifier.weight(1f),
                    placeholder = {
                        Text(
                            if (activeCartridgeIds.isEmpty()) "メッセージを入力..."
                            else "有効カートリッジ ${activeCartridgeIds.size}個を参照して質問..."
                        )
                    },
                    enabled = !isBusy
                )
                Spacer(Modifier.width(8.dp))
                Button(
                    enabled = !isBusy && inputText.isNotBlank(),
                    onClick = {
                        val userMsg = inputText
                        inputText = ""
                        messages.add(ChatMessage(isUser = true, text = userMsg))
                        scope.launch {
                            isBusy = true
                            try {
                                val reply = withContext(Dispatchers.IO) {
                                    val activeCarts = installedCartridges.filter {
                                        activeCartridgeIds.contains(it.manifest.cartridgeId)
                                    }
                                    // 1. 有効なカートリッジから知識を検索してプロンプト構築
                                    val basePrompt = if (activeCarts.isNotEmpty()) {
                       
