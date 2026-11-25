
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
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp

class MainActivity : ComponentActivity() {
    private lateinit var cartridgeManager: CartridgeManager

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        cartridgeManager = CartridgeManager(this)
        val initialResult = cartridgeManager.loadInstalled("html-web-v1")

        setContent {
            MaterialTheme {
                MainScreen(
                    initialResult = initialResult,
                    cartridgeManager = cartridgeManager,
                )
            }
        }
    }
}

@Composable
private fun MainScreen(
    initialResult: CartridgeResult,
    cartridgeManager: CartridgeManager,
) {
    val context = LocalContext.current
    val currentResult = remember { mutableStateOf(initialResult) }
    val status = remember { mutableStateOf(formatStatus(initialResult)) }
    val tapCount = remember { mutableIntStateOf(0) }
    val prompt = remember { mutableStateOf("") }
    val resultText = remember { mutableStateOf("") }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(text = "PocketCartridgeAI1", style = MaterialTheme.typography.headlineSmall)
        Text(text = status.value)

        val loadedState = currentResult.value
        if (loadedState is CartridgeResult.Failure) {
            Button(onClick = {
                tapCount.intValue += 1
                try {
                    context.assets.open("html-web-v1.pcart").use { stream ->
                        val loaded = cartridgeManager.install(stream, expectedId = "html-web-v1")
                        currentResult.value = loaded
                        status.value = formatStatus(loaded)
                        resultText.value = ""
                    }
                } catch (e: Exception) {
                    status.value = "読込エラー(${tapCount.intValue}回目): ${e.javaClass.simpleName}: ${e.message}"
                }
            }) {
                Text("カートリッジをインストール")
            }
        }

        if (loadedState is CartridgeResult.Success) {
            OutlinedTextField(
                value = prompt.value,
                onValueChange = { prompt.value = it },
                modifier = Modifier.fillMaxWidth(),
                label = { Text("HTMLコード生成リクエスト（例: form, button, flex）") },
            )

            Button(onClick = {
                try {
                    val entries = cartridgeManager.searchKnowledge(
                        cartridge = loadedState.cartridge,
                        query = prompt.value,
                        limit = 8,
                    )
                    resultText.value = cartridgeManager.buildPrompt(
                        cartridge = loadedState.cartridge,
                        userRequest = prompt.value,
                        knowledgeEntries = entries,
                    )
                } catch (e: Exception) {
                    resultText.value = "検索エラー: ${e.javaClass.simpleName}: ${e.message}\n${e.stackTraceToString().take(500)}"
                }
            }) {
                Text("ローカル知識を検索してプロンプトを作成")
            }

            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .verticalScroll(rememberScrollState()),
            ) {
                Text(text = resultText.value)
            }
        }
    }
}

private fun formatStatus(result: CartridgeResult): String = when (result) {
    is CartridgeResult.Success -> "カートリッジ読込済み: ${result.cartridge.manifest.name}"
    is CartridgeResult.Failure -> {
        val detail = result.cause?.let { " (${it.javaClass.simpleName}: ${it.message})" } ?: ""
        "${result.message}$detail"
    }
}

) {
    val context = LocalContext.current
    val currentResult = remember { mutableStateOf(initialResult) }
    val status = remember { mutableStateOf(formatStatus(initialResult)) }
    val tapCount = remember { mutableIntStateOf(0) }
    val prompt = remember { mutableStateOf("") }
    val resultText = remember { mutableStateOf("") }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(text = "PocketCartridgeAI1", style = MaterialTheme.typography.headlineSmall)
        Text(text = status.value)

        val loadedState = currentResult.value
        if (loadedState is CartridgeResult.Failure) {
            Button(onClick = {
                tapCount.intValue += 1
                val assetFiles = try {
                    context.assets.list("")?.joinToString(", ") ?: "なし"
                } catch (e: Exception) {
                    "取得失敗: ${e.message}"
                }

                try {
                    context.assets.open("html-web-v1.pcart").use { stream ->
                        val loaded = cartridgeManager.install(stream, expectedId = "html-web-v1")
                        currentResult.value = loaded
                        status.value = "${formatStatus(loaded)}\n(タップ:${tapCount.intValue} / assets:[${assetFiles}])"
                        resultText.value = ""
                    }
                } catch (e: Exception) {
                    status.value = "読込エラー(${tapCount.intValue}回目): ${e.javaClass.simpleName}: ${e.message}\nassets:[${assetFiles}]"
                }
            }) {
                Text("カートリッジをインストール")
            }
        }

        if (loadedState is CartridgeResult.Success) {
            OutlinedTextField(
                value = prompt.value,
                onValueChange = { prompt.value = it },
                modifier = Modifier.fillMaxWidth(),
                label = { Text("HTMLコード生成リクエスト（例: form, button, flex）") },
            )

            Button(onClick = {
                val entries = cartridgeManager.searchKnowledge(
                    cartridge = loadedState.cartridge,
                    query = prompt.value,
                    limit = 8,
                )
                resultText.value = cartridgeManager.buildPrompt(
                    cartridge = loadedState.cartridge,
                    userRequest = prompt.value,
                    knowledgeEntries = entries,
                )
            }) {
                Text("ローカル知識を検索してプロンプトを作成")
            }

            Text(
                text = resultText.value,
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState()),
            )
        }
    }
}

private fun formatStatus(result: CartridgeResult): String = when (result) {
    is CartridgeResult.Success -> "カートリッジ読込済み: ${result.cartridge.manifest.name}"
    is CartridgeResult.Failure -> {
        val detail = result.cause?.let { " (${it.javaClass.simpleName}: ${it.message})" } ?: ""
        "${result.message}$detail"
    }
}
