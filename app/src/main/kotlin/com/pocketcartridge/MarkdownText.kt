package com.pocketcartridge

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp

/**
 * 軽量Markdownレンダラー（依存追加なし）。
 * Gemmaが書きがちな見出し・太字・斜体・箇条書き・番号付きリスト・引用・
 * コードブロック・インラインコード・水平線・リンク・表を描画する。
 * ストリーミング中の未閉じマーカー（** や ```）でも落ちず、途中まで描画する。
 */
@Composable
fun MarkdownText(markdown: String, modifier: Modifier = Modifier) {
    val blocks = remember(markdown) { parseMarkdownBlocks(markdown) }
    SelectionContainer {
        Column(modifier = modifier.fillMaxWidth()) {
            for (block in blocks) {
                when (block) {
                    is MdBlock.Heading -> Text(
                        text = inlineMarkdown(block.text),
                        style = when (block.level) {
                            1 -> MaterialTheme.typography.titleLarge
                            2 -> MaterialTheme.typography.titleMedium
                            else -> MaterialTheme.typography.titleSmall
                        },
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.padding(top = 8.dp, bottom = 2.dp)
                    )
                    is MdBlock.Paragraph -> Text(
                        text = inlineMarkdown(block.text),
                        style = MaterialTheme.typography.bodyMedium,
                        modifier = Modifier.padding(vertical = 2.dp)
                    )
                    is MdBlock.Bullet -> Row(modifier = Modifier.padding(start = (block.indent * 16).dp, top = 1.dp, bottom = 1.dp)) {
                        Text("•  ", style = MaterialTheme.typography.bodyMedium)
                        Text(
                            text = inlineMarkdown(block.text),
                            style = MaterialTheme.typography.bodyMedium,
                            modifier = Modifier.weight(1f)
                        )
                    }
                    is MdBlock.Numbered -> Row(modifier = Modifier.padding(start = (block.indent * 16).dp, top = 1.dp, bottom = 1.dp)) {
                        Text("${block.number}.  ", style = MaterialTheme.typography.bodyMedium)
                        Text(
                            text = inlineMarkdown(block.text),
                            style = MaterialTheme.typography.bodyMedium,
                            modifier = Modifier.weight(1f)
                        )
                    }
                    is MdBlock.Quote -> Row(
                        modifier = Modifier.padding(vertical = 2.dp).height(IntrinsicSize.Min)
                    ) {
                        Box(
                            modifier = Modifier
                                .padding(end = 8.dp)
                                .background(MaterialTheme.colorScheme.outline)
                                .width(3.dp)
                                .fillMaxHeight()
                        )
                        Text(
                            text = inlineMarkdown(block.text),
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.weight(1f)
                        )
                    }
                    is MdBlock.Code -> CodeBlock(block.text)
                    MdBlock.Rule -> Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 6.dp)
                            .height(1.dp)
                            .background(MaterialTheme.colorScheme.outlineVariant)
                    )
                }
            }
        }
    }
}

/**
 * コードブロック描画。右上にコピーボタンを置き、コードだけを
 * クリップボードへコピーできるようにする。ストリーミング中の
 * 未閉じブロック（途中までのテキスト）でもそのまま動作する。
 */
@Composable
private fun CodeBlock(code: String) {
    val clipboard = LocalClipboardManager.current
    var copied by remember(code) { mutableStateOf(false) }
    LaunchedEffect(copied) {
        if (copied) {
            kotlinx.coroutines.delay(2000)
            copied = false
        }
    }
    Surface(
        modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
        color = MaterialTheme.colorScheme.surface,
        shape = MaterialTheme.shapes.small
    ) {
        Column {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Box(modifier = Modifier.weight(1f))
                TextButton(onClick = {
                    clipboard.setText(AnnotatedString(code))
                    copied = true
                }) {
                    Icon(
                        painterResource(
                            if (copied) R.drawable.ic_check else R.drawable.ic_content_copy
                        ),
                        contentDescription = null,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(if (copied) "コピーしました" else "コピー")
                }
            }
            Text(
                text = code,
                style = MaterialTheme.typography.bodySmall,
                fontFamily = FontFamily.Monospace,
                modifier = Modifier.padding(start = 10.dp, end = 10.dp, bottom = 10.dp)
            )
        }
    }
}

private sealed interface MdBlock {
    data class Heading(val level: Int, val text: String) : MdBlock
    data class Paragraph(val text: String) : MdBlock
    data class Bullet(val text: String, val indent: Int) : MdBlock
    data class Numbered(val number: String, val text: String, val indent: Int) : MdBlock
    data class Quote(val text: String) : MdBlock
    data class Code(val text: String) : MdBlock
    data object Rule : MdBlock
}

private val headingRegex = Regex("""^(#{1,6})\s+(.*)$""")
private val bulletRegex = Regex("""^(\s*)[-*+]\s+(.*)$""")
private val numberedRegex = Regex("""^(\s*)(\d+)[.)]\s+(.*)$""")
private val ruleRegex = Regex("""^\s*(-{3,}|\*{3,}|_{3,})\s*$""")
private val tableSeparatorRegex = Regex("""^\s*\|?[\s:|-]+\|?\s*$""")

private fun parseMarkdownBlocks(markdown: String): List<MdBlock> {
    val blocks = mutableListOf<MdBlock>()
    val paragraph = StringBuilder()
    fun flushParagraph() {
        if (paragraph.isNotBlank()) blocks.add(MdBlock.Paragraph(paragraph.toString().trim()))
        paragraph.clear()
    }
    var inCode = false
    val code = StringBuilder()
    for (rawLine in markdown.lines()) {
        val line = rawLine.trimEnd()
        if (line.trimStart().startsWith("```")) {
            if (inCode) {
                blocks.add(MdBlock.Code(code.toString().trimEnd('\n')))
                code.clear()
                inCode = false
            } else {
                flushParagraph()
                inCode = true
            }
            continue
        }
        if (inCode) {
            code.appendLine(line)
            continue
        }
        val trimmed = line.trim()
        when {
            trimmed.isEmpty() -> flushParagraph()
            ruleRegex.matches(line) -> { flushParagraph(); blocks.add(MdBlock.Rule) }
            headingRegex.matches(trimmed) -> {
                flushParagraph()
                val m = headingRegex.matchEntire(trimmed)!!
                blocks.add(MdBlock.Heading(m.groupValues[1].length, m.groupValues[2]))
            }
            trimmed.startsWith(">") -> {
                flushParagraph()
                blocks.add(MdBlock.Quote(trimmed.removePrefix(">").trim()))
            }
            bulletRegex.matches(line) -> {
                flushParagraph()
                val m = bulletRegex.matchEntire(line)!!
                blocks.add(MdBlock.Bullet(m.groupValues[2], m.groupValues[1].length / 2))
            }
            numberedRegex.matches(line) -> {
                flushParagraph()
                val m = numberedRegex.matchEntire(line)!!
                blocks.add(MdBlock.Numbered(m.groupValues[2], m.groupValues[3], m.groupValues[1].length / 2))
            }
            // 表の区切り行は捨て、セル行は「 | 」区切りの段落として出す
            trimmed.contains('|') && tableSeparatorRegex.matches(trimmed) && trimmed.contains('-') -> Unit
            trimmed.startsWith("|") && trimmed.endsWith("|") -> {
                flushParagraph()
                val cells = trimmed.trim('|').split('|').map { it.trim() }
                blocks.add(MdBlock.Paragraph(cells.joinToString("　|　")))
            }
            else -> {
                if (paragraph.isNotEmpty()) paragraph.append('\n')
                paragraph.append(line)
            }
        }
    }
    if (inCode) blocks.add(MdBlock.Code(code.toString().trimEnd('\n')))
    flushParagraph()
    return blocks
}

/** インライン装飾。未閉じマーカーは末尾まで装飾として扱い、記号自体は出さない。 */
@Composable
private fun inlineMarkdown(text: String): AnnotatedString {
    val codeBackground = MaterialTheme.colorScheme.surface
    val linkColor = MaterialTheme.colorScheme.primary
    return remember(text, codeBackground, linkColor) {
        buildAnnotatedString {
            var i = 0
            while (i < text.length) {
                when {
                    text.startsWith("**", i) || text.startsWith("__", i) -> {
                        val marker = text.substring(i, i + 2)
                        val end = text.indexOf(marker, i + 2)
                        val inner = if (end >= 0) text.substring(i + 2, end) else text.substring(i + 2)
                        withStyle(SpanStyle(fontWeight = FontWeight.Bold)) { append(inner) }
                        i = if (end >= 0) end + 2 else text.length
                    }
                    text.startsWith("~~", i) -> {
                        val end = text.indexOf("~~", i + 2)
                        val inner = if (end >= 0) text.substring(i + 2, end) else text.substring(i + 2)
                        withStyle(SpanStyle(textDecoration = TextDecoration.LineThrough)) { append(inner) }
                        i = if (end >= 0) end + 2 else text.length
                    }
                    text[i] == '`' -> {
                        val end = text.indexOf('`', i + 1)
                        val inner = if (end >= 0) text.substring(i + 1, end) else text.substring(i + 1)
                        withStyle(
                            SpanStyle(fontFamily = FontFamily.Monospace, background = codeBackground)
                        ) { append(inner) }
                        i = if (end >= 0) end + 1 else text.length
                    }
                    text[i] == '[' -> {
                        val close = text.indexOf("](", i + 1)
                        val paren = if (close >= 0) text.indexOf(')', close + 2) else -1
                        if (close >= 0 && paren >= 0) {
                            withStyle(
                                SpanStyle(color = linkColor, textDecoration = TextDecoration.Underline)
                            ) { append(text.substring(i + 1, close)) }
                            i = paren + 1
                        } else {
                            append(text[i]); i++
                        }
                    }
                    text[i] == '*' || text[i] == '_' -> {
                        val end = text.indexOf(text[i], i + 1)
                        if (end > i + 1) {
                            withStyle(SpanStyle(fontStyle = FontStyle.Italic)) {
                                append(text.substring(i + 1, end))
                            }
                            i = end + 1
                        } else {
                            append(text[i]); i++
                        }
                    }
                    else -> { append(text[i]); i++ }
                }
            }
        }
    }
}
