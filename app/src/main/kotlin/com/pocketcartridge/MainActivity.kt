package com.pocketcartridge

import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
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

    val translator = remember { OfflineTranslator() }
    val internalModelFile = remember { File(context.filesDir, "gemma-4-E2B-it.litertlm") }
    var engine by remember { mutableStateOf<Engine?>(null) }
    var statusText by remember { mutableStateOf("未起動：モデルを選択して起動してください") }
    var inputText by remember { mutableStateOf("") }
    var isBusy by remember { mutableStateOf(false) }
    val messages = remember { mutableStateListOf<ChatMessage>() }

    DisposableEffect(Unit) { onDispose { engine?.close() } }

    suspend fun initEngine() {
        statusText = "翻訳辞書を確認中..."
        withContext(Dispatchers.IO) { translator.ensureModelsReady() }
        statusText = "Gemma 4 E2B 起動中..."
        engine = withContext(Dispatchers.IO) {
            Engine(EngineConfig(modelPath = internalModelFile.absolutePath, backend = Backend.CPU(), maxNumTokens = 2048)).apply { initialize() }
        }
        statusText = "待機中（英語経由・日本語チャット）"
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            isBusy = true
            try {
                statusText = "モデルをコピー中（数秒待ちます）..."
                withContext(Dispatchers.IO) {
                    context.contentResolver.openInputStream(uri)?.use { input ->
                        FileOutputStream(internalModelFile).use { output -> input.copyTo(output, 1024 * 1024) }
                    }
                }
                initEngine()
            } catch (e: Exception) {
                statusText = "エラー: e.javaClass.simpleName: {e.message}"
            } finally { isBusy = false }
        }
    }

    Column(modifier = Modifier.fillMaxSize().padding(12.dp)) {
        Text("PocketCartridgeAI1", style = MaterialTheme.typography.titleMedium)
        Text(statusText, style = MaterialTheme.typography.bodySmall)
        Spacer(Modifier.height(8.dp))

        if (engine == null) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (internalModelFile.exists()) {
                    Button(enabled = !isBusy, onClick = {
                        scope.launch {
                            isBusy = true
                            try { initEngine() } catch (e: Exception) { statusText = "エラー: \${e.message}" } finally { isBusy = false }
                        }
                    }) { Text("保存済みモデルで即起動") }
                }
                OutlinedButton(enabled = !isBusy, onClick = { picker.launch(arrayOf("*/*")) }) {
                    Text("Downloadからモデル選択")
                }
            }
        } else {
            // チャット履歴エリア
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
                                Text(if (msg.isUser) "あなた" else "Gemma 4", style = MaterialTheme.typography.labelMedium, modifier = Modifier.weight(1f))
                                TextButton(onClick = { clipboard.setText(AnnotatedString(msg.text)) }) { Text("コピー") }
                            }
                            SelectionContainer { Text(msg.text) }
                        }
                    }
                }
            }

            // 下部入力バー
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
                        val userMsg = inputText
                        inputText = ""
                        messages.add(ChatMessage(true, userMsg))
                        scope.launch {
                            isBusy = true
                            try {
                                statusText = "英語に翻訳中..."
                                val enPrompt = withContext(Dispatchers.IO) { translator.toEnglish(userMsg) }
                                statusText = "Gemma 4 思考・生成中..."
                                val enRes = withContext(Dispatchers.IO) {
                                    val conv = engine!!.createConversation(ConversationConfig())
                                    try { conv.sendMessage(enPrompt).toString() } finally { conv.close() }
                                }
                                statusText = "日本語に翻訳中..."
                                val jaRes = withContext(Dispatchers.IO) { translateKeepingCode(translator, enRes) }
                                messages.add(ChatMessage(false, jaRes))
                                statusText = "待機中"
                            } catch (e: Exception) {
                                messages.add(ChatMessage(false, "エラー: \${e.message}"))
                                statusText = "エラー発生"
                            } finally { isBusy = false }
                        }
                    }
                ) { Text("送信") }
            }
        }
    }
}

private suspend fun translateKeepingCode(translator: OfflineTranslator, text: String): String {
    val fence = "```"
    return text.split(fence).mapIndexed { index, part ->
        if (index % 2 == 1) fence + part + fence
        else if (part.isBlank()) part else translator.toJapanese(part)
    }.joinToString("")
}
