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
import kotlin.math.round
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

    /** Evaluates each non-empty line; returns "line = value" strings. */
    fun evaluateBlock(block: String): List<String> {
        val variables = mutableMapOf<String, Double>()
        val results = mutableListOf<String>()
        for (rawLine in block.lines()) {
            val line = rawLine.trim().trimEnd(';')
            if (line.isEmpty() || line.startsWith("#") || line.startsWith("//")) continue
            val assignment = Regex("""^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$""").matchEntire(line)
            if (assignment != null) {
                val name = assignment.groupValues[1]
                val value = evaluate(assignment.groupValues[2], variables)
                variables[name] = value
                results.add("$name = ${format(value)}")
            } else {
                val value = evaluate(line, variables)
                results.add("$line = ${format(value)}")
            }
        }
        return results
    }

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
        return if (value == floor(value) && abs(value) < 1e15) {
            value.toLong().toString()
        } else {
            // Trim trailing zeros from a fixed-point rendering.
            String.format(java.util.Locale.US, "%.10f", value).trimEnd('0').trimEnd('.')
        }
    }

    private class Parser(
        private val text: String,
        private val variables: Map<String, Double>
    ) {
        var pos = 0
            private set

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
            var value = parsePower()
            while (true) {
                when (peek()) {
                    '*' -> { pos++; value *= parsePower() }
                    '/' -> {
                        pos++
                        val divisor = parsePower()
                        if (divisor == 0.0) throw CalcException("0で割れません")
                        value /= divisor
                    }
                    '%' -> {
                        pos++
                        val divisor = parsePower()
                        if (divisor == 0.0) throw CalcException("0で割れません")
                        value %= divisor
                    }
                    else -> return value
                }
            }
        }

        private fun parsePower(): Double {
            val base = parseUnary()
            return if (peek() == '^') {
                pos++
                base.pow(parsePower()) // right-associative
            } else {
                base
            }
        }

        private fun parseUnary(): Double {
            return when (peek()) {
                '-' -> { pos++; -parseUnary() }
                '+' -> { pos++; parseUnary() }
                else -> parsePrimary()
            }
        }

        private fun parsePrimary(): Double {
            val c = peek() ?: throw CalcException("式が途中で終わっています")
            return when {
                c == '(' -> {
                    pos++
                    val value = parseExpression()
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
                    c.isDigit() || c == '_' || c == ',' -> pos++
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
            val raw = text.substring(start, pos).replace("_", "").replace(",", "")
            return raw.toDoubleOrNull() ?: throw CalcException("数値として読めません: $raw")
        }

        private fun parseIdentifier(): Double {
            val start = pos
            while (pos < text.length && (text[pos].isLetterOrDigit() || text[pos] == '_')) pos++
            val name = text.substring(start, pos)
            if (peek() == '(') {
                pos++
                val args = mutableListOf<Double>()
                if (peek() != ')') {
                    args.add(parseExpression())
                    while (peek() == ',') {
                        pos++
                        args.add(parseExpression())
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
                "round" -> round(one())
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
                else -> throw CalcException("未対応の関数です: $name")
            }
        }
    }
}
