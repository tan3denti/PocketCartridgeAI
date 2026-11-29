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
import com.google.ai.edge.litertlm.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import java.util.zip.ZipInputStream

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

    val internalModelFile = remember { File(context.filesDir, "gemma-4-E2B-it.litertlm") }
    val opusDir = remember { File(context.filesDir, "opus").apply { mkdirs() } }
    val cartridgeManager = remember { CartridgeManager(context) }

    var engine by remember { mutableStateOf<Engine?>(null) }
    var translator by remember { mutableStateOf<OpusTranslator?>(null) }
    var statusText by remember { mutableStateOf("未起動：Gemmaモデル（＋任意でOPUS翻訳・カートリッジ）を選択してください") }
    var inputText by remember { mutableStateOf("") }
    var isBusy by remember { mutableStateOf(false) }
    var readyTrigger by remember { mutableIntStateOf(0) }
    var useOpusTranslation by remember { mutableStateOf(false) } // デフォルトはGemma日本語直結（切り替え可）
    var showCartridgeDialog by remember { mutableStateOf(false) }

    val messages = remember { mutableStateListOf<ChatMessage>() }
    val installedCartridges = remember { mutableStateListOf<Cartridge>() }
    val activeCartridgeIds = remember { mutableStateListOf<String>() }

    // インストール済みカートリッジの再読み込み関数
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
        // 削除されたIDを有効リストから除外
        activeCartridgeIds.retainAll(loaded.map { it.manifest.cartridgeId }.toSet())
        if (autoSelectNewId != null && !activeCartridgeIds.contains(autoSelectNewId)) {
            activeCartridgeIds.add(autoSelectNewId)
        }
    }

    // 起動時に既存のカートリッジを自動読み込み
    LaunchedEffect(Unit) {
        withContext(Dispatchers.IO) {
            // 起動時はインストール済みを読み込む
        }
        refreshCartridges()
    }

    DisposableEffect(Unit) {
        onDispose {
            engine?.close()
            translator?.close()
        }
    }

    val requiredOpusFiles = remember {
        listOf(
            "ja_en_encoder.onnx", "ja_en_decoder.onnx", "ja_en_source.spm", "ja_en_target.spm", "ja_en_vocab.json",
            "en_ja_encoder.onnx", "en_ja_decoder.onnx", "en_ja_source.spm", "en_ja_target.spm", "en_ja_vocab.json"
        )
    }

    fun isOpusReady(): Boolean {
        @Suppress("UNUSED_EXPRESSION")
        readyTrigger
        return requiredOpusFiles.all { name ->
            val f = File(opusDir, name)
            f.exists() && f.length() > 0L
        }
    }

    fun isGemmaReady(): Boolean {
        @Suppress("UNUSED_EXPRESSION")
        readyTrigger
        return internalModelFile.exists() && internalModelFile.length() > 0L
    }

    suspend fun initAll() {
        if (!isGemmaReady()) {
            statusText = "Gemma 4 モデルが未選択です"
            return
        }
        if (isOpusReady()) {
            try {
                statusText = "OPUS-MT 翻訳エンジンを読み込み中..."
                val op = withContext(Dispatchers.IO) { OpusTranslator(opusDir) }
                translator = op
            } catch (e: Exception) {
                statusText = "OPUS初期化エラー（直結モードで続行）: ${e.message}"
            }
        }

        try {
            statusText = "Gemma 4 E2B 起動中（数秒かかります）..."
            engine = withContext(Dispatchers.IO) {
                Engine(
                    EngineConfig(
                        modelPath = internalModelFile.absolutePath,
                        backend = Backend.CPU(),
                        maxNumTokens = 2048
                    )
                ).apply { initialize() }
            }
            statusText = "待機中（Gemma 4 E2B 準備完了）"
        } catch (e: Exception) {
            statusText = "Gemma初期化エラー: ${e.javaClass.simpleName}:${e.message}"
        }
    }

    // 1. フォルダを選択して .pcart を作成＆即インストール（SAF）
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

    val opusZipPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            isBusy = true
            try {
                statusText = "OPUS-MT ZIPを解凍中..."
                withContext(Dispatchers.IO) {
                    opusDir.listFiles()?.forEach { it.delete() }
                    context.contentResolver.openInputStream(uri)?.use { rawInput ->
                        ZipInputStream(BufferedInputStream(rawInput)).use { zis ->
                            var entry = zis.nextEntry
                            while (entry != null) {
                                if (!entry.isDirectory) {
                                    val fileName = File(entry.name).name
                                    if (fileName.isNotEmpty() && !fileName.startsWith(".")) {
                                        FileOutputStream(File(opusDir, fileName)).use { out -> zis.copyTo(out) }
                                    }
                                }
                                zis.closeEntry()
                                entry = zis.nextEntry
                            }
                        }
                    }
                }
                readyTrigger++
                statusText = "OPUS-MT 翻訳モデル展開完了"
                if (isGemmaReady() && engine == null) initAll()
            } catch (e: Exception) {
                opusDir.listFiles()?.forEach { it.delete() }
                readyTrigger++
                statusText = "ZIP展開エラー: ${e.javaClass.simpleName}:${e.message}"
            } finally {
                isBusy = false
            }
        }
    }

    // カートリッジ管理ダイアログ（起動前でもチャット中でも開ける）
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
        // ヘッダーバー（タイトル ＋ カートリッジボタン ＋ 翻訳モード切替）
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
                    selected = useOpusTranslation,
                    onClick = { useOpusTranslation = !useOpusTranslation },
                    label = { Text(if (useOpusTranslation) "OPUS翻訳" else "日本語直結") }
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
            // 起動前のセットアップ画面（ここでもカートリッジ事前読み込み可能）
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(enabled = !isBusy, onClick = { gemmaPicker.launch(arrayOf("/")) }) {
                        Text(if (isGemmaReady()) "Gemmaモデル (済)" else "1. Gemmaモデルを選択")
                    }
                    OutlinedButton(enabled = !isBusy, onClick = { opusZipPicker.launch(arrayOf("/")) }) {
                        Text(if (isOpusReady()) "OPUS翻訳ZIP (済)" else "2. OPUS翻訳ZIP (任意)")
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
            // チャット画面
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
                        messages.ad
