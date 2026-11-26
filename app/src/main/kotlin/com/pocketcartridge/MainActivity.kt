package com.pocketcartridge

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import java.io.FileOutputStream


class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                GemmaTestScreen()
            }
        }
    }
}

@Composable
private fun GemmaTestScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val translator = remember { OfflineTranslator() }
    val engineState = remember { mutableStateOf<Engine?>(null) }
    val statusText = remember { mutableStateOf("未初期化：下のボタンでモデルと翻訳辞書を準備してください") }
    val prompt = remember { mutableStateOf("スイカゲームの簡単なHTMLとJSのコードを書いて") }
    val englishDebugText = remember { mutableStateOf("") }
    val resultText = remember { mutableStateOf("") }
    val isBusy = remember { mutableStateOf(false) }

    // 画面終了時にエンジンを解放
    DisposableEffect(Unit) {
        onDispose {
            engineState.value?.close()
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(text = "PocketCartridgeAI1 - Gemma 4 E2B テスト", style = MaterialTheme.typography.titleMedium)
        Text(text = statusText.value, style = MaterialTheme.typography.bodySmall)

        // 1. ファイル選択＆初期化ボタン
        if (engineState.value == null) {
            val internalModelFile = remember { File(context.filesDir, "gemma-4-E2B-it.litertlm") }

            val filePickerLauncher = rememberLauncherForActivityResult(
                contract = ActivityResultContracts.OpenDocument()
            ) { uri: Uri? ->
                if (uri == null) return@rememberLauncherForActivityResult
                scope.launch {
                    isBusy.value = true
                    try {
                        statusText.value = "1/3: 翻訳辞書を確認中..."
                        withContext(Dispatchers.IO) { translator.ensureModelsReady() }

                        statusText.value = "2/3: モデルをアプリ内部へコピー中（2.6GB・数秒待ちます）..."
                        withContext(Dispatchers.IO) {
                            context.contentResolver.openInputStream(uri)?.use { input ->
                                FileOutputStream(internalModelFile).use { output ->
                                    input.copyTo(output, bufferSize = 1024 * 1024)
                                }
                            }
                        }

                        statusText.value = "3/3: Gemma 4 E2B エンジンを起動中..."
                        val engine = withContext(Dispatchers.IO) {
                            Engine(
                                EngineConfig(
                                    modelPath = internalModelFile.absolutePath,
                                    backend = Backend.CPU(),
                                    maxNumTokens = 1024,
                                )
                            ).apply { initialize() }
                        }
                        engineState.value = engine
                        statusText.value = "準備完了！Gemma 4 E2B 待機中"
                    } catch (e: Exception) {
                        statusText.value = "初期化エラー: ${e.javaClass.simpleName}: ${e.message}"
                    } finally {
                        isBusy.value = false
                    }
                }
            }

            Button(
                enabled = !isBusy.value,
                onClick = { filePickerLauncher.launch(arrayOf("*/*")) }
            ) {
                Text("Downloadからモデルファイルを選択して起動")
            }
        }

        // 2. 生成実行エリア（エンジン起動後に表示）
        if (engineState.value != null) {
            OutlinedTextField(
                value = prompt.value,
                onValueChange = { prompt.value = it },
                modifier = Modifier.fillMaxWidth(),
                label = { Text("日本語でリクエストを入力") },
                enabled = !isBusy.value,
            )

            Button(
                enabled = !isBusy.value && prompt.value.isNotBlank(),
                onClick = {
                    val engine = engineState.value ?: return@Button
                    scope.launch {
                        isBusy.value = true
                        resultText.value = ""
                        englishDebugText.value = ""
                        try {
                            // Step 1: 日本語 -> 英語
                            statusText.value = "Step 1/3: 日本語を英語に翻訳中..."
                            val englishPrompt = withContext(Dispatchers.IO) {
                                translator.toEnglish(prompt.value)
                            }
                            englishDebugText.value = "【英語プロンプト】\n\$englishPrompt"

                            // Step 2: Gemma 4 E2B で英語推論
                            statusText.value = "Step 2/3: Gemma 4 E2B が英語で生成中..."
                            val englishResponse = withContext(Dispatchers.IO) {
                                val conversation = engine.createConversation(ConversationConfig())
                                try {
                                    conversation.sendMessage(englishPrompt).toString()
                                } finally {
                                    conversation.close()
                                }
                            }

                            // Step 3: 英語 -> 日本語（コードブロックは保護）
                            statusText.value = "Step 3/3: 解説文を日本語に翻訳中..."
                            val finalJapanese = withContext(Dispatchers.IO) {
                                translatePreservingCodeBlocks(translator, englishResponse)
                            }

                            resultText.value = finalJapanese
                            statusText.value = "生成完了"
                        } catch (e: Exception) {
                            statusText.value = "生成エラー: $e.javaClass.simpleName: ${e.message}"
                        } finally {
                            isBusy.value = false
                        }
                    }
                }
            ) {
                Text(if (isBusy.value) "処理中..." else "英語経由で生成して日本語で表示")
            }
        }

        // 3. 結果表示エリア（スクロール可能）
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            if (englishDebugText.value.isNotEmpty()) {
                Text(
                    text = englishDebugText.value,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.secondary,
                )
            }
            Text(text = resultText.value)
        }
    }
}

private suspend fun translatePreservingCodeBlocks(
    translator: OfflineTranslator,
    englishText: String,
): String {
    val parts = englishText.split("```")
    val translatedParts = parts.mapIndexed { index, part ->
        if (index % 2 == 1) {
            "```\$part```"
        } else {
            if (part.isBlank()) part else translator.toJapanese(part)
        }
    }
    return translatedParts.joinToString("")
}
