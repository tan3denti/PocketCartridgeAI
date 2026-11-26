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

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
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
    implementation("com.google.mlkit:translate:17.0.3")
}
dependencies {
    // 既存の依存関係...

    // LiteRT-LM Android SDK
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.19.1")
}
dependencies {
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.19.1")
    // オフライン日英・英日翻訳（約30MBの軽量モデルを自動取得）
    implementation("com.google.mlkit:translate:17.0.3")
}
