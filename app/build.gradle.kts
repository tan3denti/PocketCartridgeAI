import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.pocketcartridge"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.pocketcartridge"
        minSdk = 31
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation(platform("androidx.compose:compose-bom:2024.10.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui-tooling-preview")
    debugImplementation("androidx.compose.ui:ui-tooling")

    // LiteRT-LM Android SDK (Gemma 4 E2B)
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.19.1")

    // ONNX Runtime Android（翻訳専用モデル実行エンジン）
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")

    // NLLB-200 用の SentencePiece トークナイザー
    implementation("ai.djl.sentencepiece:sentencepiece:0.31.1")

}
