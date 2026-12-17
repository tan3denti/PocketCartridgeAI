package com.pocketcartridge

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.asin
import kotlin.math.atan
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Small, dependency-free arithmetic evaluator (recursive descent parser).
 *
 * The model writes calculation steps in a fenced ```calc block and the app
 * evaluates them here, so arithmetic does not depend on the model's mental
 * math. Supported: + - * / % ^, parentheses, unary minus, variables via
 * assignment lines (name = expression), constants pi/e/tau, and the
 * functions sqrt, abs, floor, ceil, round, sin, cos, tan, asin, acos, atan,
 * log/ln, log10, exp, min, max, pow.
 */
object Calculator {

    class CalcException(message: String) : Exception(message)

    // 代入を禁止する定数名。
    private val CONSTANTS = setOf("pi", "e", "tau")

    // 再帰下降パーサーのネスト上限。
    private const val MAX_DEPTH = 200

    /**
     * Evaluates each non-empty line; returns "line = value" strings.
     * Pass the same [variables] map across blocks of one reply so a model that
     * splits its calc into several blocks can reuse earlier definitions.
     */
    fun evaluateBlock(
        block: String,
        variables: MutableMap<String, Double> = mutableMapOf(),
    ): List<String> {
        val results = mutableListOf<String>()
        for (rawLine in block.lines()) {
            // 行末の # コメントは落とす（calc内に文字列は無いので # 以降は常にコメント）。
            // モデルが書きがちな × ÷ − や全角数字もASCIIに寄せる。
            val line = normalize(rawLine.substringBefore('#')).trim().trimEnd(';')
            if (line.isEmpty() || line.startsWith("//")) continue
            val assignment = Regex("""^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$""").matchEntire(line)
            try {
                if (assignment != null) {
                    val name = assignment.groupValues[1]
                    // 定数名への代入は、表示と実際の値が食い違うためエラーにする。
                    if (name in CONSTANTS) {
                        throw CalcException("定数 $name には代入できません")
                    }
                    val value = evaluate(assignment.groupValues[2], variables)
                    variables[name] = value
                    results.add("$name = ${format(value)}")
                } else {
                    val value = evaluate(line, variables)
                    results.add("$line = ${format(value)}")
                }
            } catch (e: CalcException) {
                // 1行のエラーで成功済みの行まで消さないよう、行ごとに記録して続ける。
                results.add("$line → エラー: ${e.message}")
            } catch (e: StackOverflowError) {
                results.add("$line → エラー: 式が深すぎます")
            }
        }
        return results
    }

    private fun normalize(text: String): String = text.map { c ->
        when (c) {
            in '０'..'９' -> '0' + (c - '０')
            '．' -> '.'
            '×', '✕', '＊' -> '*'
            '÷', '／' -> '/'
            '−', '－' -> '-'
            '＋' -> '+'
            else -> c
        }
    }.joinToString("")

    fun evaluate(expression: String, variables: Map<String, Double> = emptyMap()): Double {
        val parser = Parser(expression, variables)
        val value = parser.parseExpression()
        parser.skipSpaces()
        if (!parser.atEnd()) {
            throw CalcException("式の末尾に解釈できない文字があります: ${expression.substring(parser.pos)}")
        }
        if (value.isNaN() || value.isInfinite()) {
            throw CalcException("計算結果が有限の数になりませんでした")
        }
        return value
    }

    fun format(value: Double): String {
        if (value == floor(value) && abs(value) < 1e15) {
            return value.toLong().toString()
        }
        // 大きい数は指数表記（1.281e+11）だと読みにくいので、小数部を残して通常表記にする。
        if (abs(value) >= 1e7 && abs(value) < 1e15) {
            val rendered = String.format(java.util.Locale.US, "%.6f", value)
            return rendered.trimEnd('0').trimEnd('.')
        }
        // 小さい数・大きい数でも精度が落ちないよう有効数字10桁（%.10g相当）で表示する。
        val rendered = String.format(java.util.Locale.US, "%.10g", value)
        // %gが残す末尾のゼロを、指数部を壊さずに取り除く。
        val exponentIndex = rendered.indexOf('e')
        val mantissa = if (exponentIndex >= 0) rendered.substring(0, exponentIndex) else rendered
        val exponent = if (exponentIndex >= 0) rendered.substring(exponentIndex) else ""
        return mantissa.trimEnd('0').trimEnd('.') + exponent
    }

    private class Parser(
        private val text: String,
        private val variables: Map<String, Double>
    ) {
        var pos = 0
            private set

        // 深いネストによるStackOverflowErrorを防ぐための再帰深度。
        private var depth = 0

        private inline fun <T> withDepth(block: () -> T): T {
            depth++
            if (depth > MAX_DEPTH) {
                depth--
                throw CalcException("式のネストが深すぎます")
            }
            try {
                return block()
            } finally {
                depth--
            }
        }

        fun atEnd(): Boolean = pos >= text.length

        fun skipSpaces() {
            while (pos < text.length && text[pos].isWhitespace()) pos++
        }

        private fun peek(): Char? {
            skipSpaces()
            return if (pos < text.length) text[pos] else null
        }

        private fun expect(c: Char) {
            if (peek() != c) throw CalcException("'$c' が必要です (位置 $pos)")
            pos++
        }

        fun parseExpression(): Double {
            var value = parseTerm()
            while (true) {
                when (peek()) {
                    '+' -> { pos++; value += parseTerm() }
                    '-' -> { pos++; value -= parseTerm() }
                    else -> return value
                }
            }
        }

        private fun parseTerm(): Double {
            var value = parseUnary()
            while (true) {
                when (peek()) {
                    '*' -> { pos++; value *= parseUnary() }
                    '/' -> {
                        // Python風の切り捨て除算 // も受ける（商と余りの質問でモデルが書きがち）。
                        val floorDiv = text.getOrNull(pos + 1) == '/'
                        pos += if (floorDiv) 2 else 1
                        val divisor = parseUnary()
                        if (divisor == 0.0) throw CalcException("0で割れません")
                        value = if (floorDiv) floor(value / divisor) else value / divisor
                    }
                    '%' -> {
                        pos++
                        val divisor = parseUnary()
                        if (divisor == 0.0) throw CalcException("0で割れません")
                        value %= divisor
                    }
                    else -> return value
                }
            }
        }

        // 単項マイナスはべき乗より弱くする（-2^2 = -(2^2) = -4）。
        // 指数側はparseUnaryを通すので 2^-2 も書ける。^は右結合。
        private fun parsePower(): Double {
            val base = parsePrimary()
            // Python風の ** もべき乗として受ける（^ と同じ優先順位・右結合）。
            val isPow = peek() == '^' || (peek() == '*' && text.getOrNull(pos + 1) == '*')
            return if (isPow) {
                pos += if (text[pos] == '*') 2 else 1
                withDepth { base.pow(parseUnary()) }
            } else {
                base
            }
        }

        private fun parseUnary(): Double {
            return when (peek()) {
                '-' -> { pos++; withDepth { -parseUnary() } }
                '+' -> { pos++; withDepth { parseUnary() } }
                else -> parsePower()
            }
        }

        private fun parsePrimary(): Double {
            val c = peek() ?: throw CalcException("式が途中で終わっています")
            return when {
                c == '(' -> {
                    pos++
                    val value = withDepth { parseExpression() }
                    expect(')')
                    value
                }
                c.isDigit() || c == '.' -> parseNumber()
                c.isLetter() || c == '_' -> parseIdentifier()
                else -> throw CalcException("解釈できない文字です: '$c'")
            }
        }

        private fun parseNumber(): Double {
            val start = pos
            var seenDot = false
            while (pos < text.length) {
                val c = text[pos]
                when {
                    // カンマは関数の引数区切りなので数値に含めない（桁区切りは禁止）。
                    c.isDigit() || c == '_' -> pos++
                    c == '.' && !seenDot -> { seenDot = true; pos++ }
                    (c == 'e' || c == 'E') && pos > start -> {
                        // Scientific notation, only if digits follow.
                        var look = pos + 1
                        if (look < text.length && (text[look] == '+' || text[look] == '-')) look++
                        if (look < text.length && text[look].isDigit()) {
                            pos = look
                            while (pos < text.length && text[pos].isDigit()) pos++
                        } else {
                            break
                        }
                    }
                    else -> break
                }
            }
            val raw = text.substring(start, pos).replace("_", "")
            return raw.toDoubleOrNull() ?: throw CalcException("数値として読めません: $raw")
        }

        private fun parseIdentifier(): Double {
            val start = pos
            while (pos < text.length && (text[pos].isLetterOrDigit() || text[pos] == '_')) pos++
            var name = text.substring(start, pos)
            // math.sqrt / math.pi のようなPython風の接頭辞は落とす。
            if (name == "math" && peek() == '.') {
                pos++
                skipSpaces()
                val subStart = pos
                while (pos < text.length && (text[pos].isLetterOrDigit() || text[pos] == '_')) pos++
                name = text.substring(subStart, pos)
            }
            if (peek() == '(') {
                pos++
                val args = mutableListOf<Double>()
                // 関数の入れ子も再帰深度の上限で守る。
                withDepth {
                    if (peek() != ')') {
                        args.add(parseExpression())
                        while (peek() == ',') {
                            pos++
                            args.add(parseExpression())
                        }
                    }
                }
                expect(')')
                return callFunction(name, args)
            }
            return when (name) {
                "pi" -> Math.PI
                "e" -> Math.E
                "tau" -> 2 * Math.PI
                else -> variables[name]
                    ?: throw CalcException("未定義の変数です: $name")
            }
        }

        private fun callFunction(name: String, args: List<Double>): Double {
            fun one(): Double =
                args.singleOrNull() ?: throw CalcException("$name には引数が1つ必要です")
            fun two(): Pair<Double, Double> =
                if (args.size == 2) args[0] to args[1]
                else throw CalcException("$name には引数が2つ必要です")
            return when (name) {
                "sqrt" -> sqrt(one())
                "abs" -> abs(one())
                "floor" -> floor(one())
                "ceil" -> ceil(one())
                // 銀行丸めではなく一般的な四捨五入にする（負数も -2.5 → -2 と自然に丸まる）。
                "round" -> if (args.size == 2) {
                    // Python風 round(x, n): 小数第n位で四捨五入。
                    val factor = 10.0.pow(args[1])
                    floor(args[0] * factor + 0.5) / factor
                } else {
                    floor(one() + 0.5)
                }
                // Python風の型変換も受ける。int は0方向への切り捨て。
                "int", "trunc" -> one().let { if (it >= 0) floor(it) else ceil(it) }
                "float" -> one()
                "sin" -> sin(one())
                "cos" -> cos(one())
                "tan" -> tan(one())
                "asin" -> asin(one())
                "acos" -> acos(one())
                "atan" -> atan(one())
                "log", "ln" -> ln(one())
                "log10" -> log10(one())
                "exp" -> exp(one())
                "min" -> args.minOrNull() ?: throw CalcException("min には引数が必要です")
                "max" -> args.maxOrNull() ?: throw CalcException("max には引数が必要です")
                "pow" -> two().let { (a, b) -> a.pow(b) }
                // モデルがPython風に print(x) と書くことがあるため、そのまま値を返す。
                "print" -> one()
                else -> throw CalcException("未対応の関数です: $name")
            }
        }
    }
}
