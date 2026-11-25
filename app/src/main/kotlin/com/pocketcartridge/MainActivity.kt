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
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import java.io.File

class MainActivity : ComponentActivity() {
    private lateinit var cartridgeManager: CartridgeManager

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        cartridgeManager = CartridgeManager(this)

        val cartridgeFile = File(filesDir.parentFile?.parentFile, "html-web-v1.pcart")
        val result = cartridgeManager.loadInstalled("html-web-v1")

        setContent {
            MaterialTheme {
                MainScreen(
                    initialResult = result,
                    cartridgeFile = cartridgeFile,
                    cartridgeManager = cartridgeManager,
                )
            }
        }
    }
}

@Composable
private fun MainScreen(
    initialResult: CartridgeResult,
    cartridgeFile: File,
    cartridgeManager: CartridgeManager,
) {
    val status = remember { mutableStateOf(initialResultStatus(initialResult)) }
    val prompt = remember { mutableStateOf("") }
    val resultText = remember { mutableStateOf("") }

    Column(
        modifier = Modifier.fillMaxSize().padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(text = "PocketCartridgeAI1")
        Text(text = status.value)

        if (initialResult is CartridgeResult.Failure) {
            Button(onClick = {
                if (cartridgeFile.isFile) {
                    val loaded = cartridgeManager.install(cartridgeFile.inputStream())
                    status.value = initialResultStatus(loaded)
                    resultText.value = ""
                } else {
                    status.value = "リポジトリの html-web-v1.pcart を assets またはアプリストレージへ配置してください"
                }
            }) {
                Text("カートリッジをインストール")
            }
        }

        if (initialResult is CartridgeResult.Success) {
            OutlinedTextField(
                value = prompt.value,
                onValueChange = { prompt.value = it },
                modifier = Modifier.fillMaxWidth(),
                label = { Text("HTMLコード生成リクエスト") },
            )

            Button(onClick = {
                val entries = cartridgeManager.searchKnowledge(
                    cartridge = initialResult.cartridge,
                    query = prompt.value,
                    limit = 8,
                )
                resultText.value = cartridgeManager.buildPrompt(
                    cartridge = initialResult.cartridge,
                    userRequest = prompt.value,
                    knowledgeEntries = entries,
                )
            }) {
                Text("ローカル知識を検索してプロンプトを作成")
            }

            Text(
                text = resultText.value,
                modifier = Modifier.fillMaxWidth().verticalScroll(rememberScrollState()),
            )
        }
    }
}

private fun initialResultStatus(result: CartridgeResult): String = when (result) {
    is CartridgeResult.Success -> "カートリッジ読込済み: ${result.cartridge.manifest.name}"
    is CartridgeResult.Failure -> result.message
}
